#!/usr/bin/env python3
"""
examples/bugs_refactor/analyze_selfplay_knn_mix.py

KNN "source-mix" drift analysis for self-play.

Instead of reporting raw cosine similarities (which can be hard to interpret due to scale),
this script:

1) Builds a *combined* reference pool from multiple BugBench splits (shared task IDs).
   Each pool item gets a source label: "<dataset>:<split>".

2) For each checkpoint:
   - Generate one buggy solution per eval task (BigCodeBench, etc.)
   - Embed each generated bug (diff or buggy) using the same CodeEmbedder cfg
   - Retrieve top-K nearest neighbors from the *combined* pool
     EXCLUDING:
       - any pool items whose task_id matches the eval task's task_id
         (this implements “exclude itself and all other bugs from the same task id”)

3) For each generated bug, compute a histogram over neighbor sources:
   frac[source] = (# neighbors from that source) / K

4) Aggregate across the batch to produce:
   - mean neighbor fraction per source (global drift curve)
   - optional per-example neighbor lists / histograms for debugging

Runs each checkpoint in a fresh subprocess to avoid vLLM memory issues.

Example (multi-ckpt):
python -m examples.bugs_refactor.analyze_selfplay_knn_mix \
  --ckpt_glob "$HOME/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_*/actor_merged" \
  --base_tokenizer "Qwen/Qwen2.5-Coder-7B-Instruct" \
  --eval_dataset bigcodebench --eval_split test_small --n_eval_tasks 128 --eval_seed 123 \
  --pool_datasets "bugbench:test_small,bugbench_human:test_small,bugbench_base:test_small,bugbench_qwen7b_sampled:test_small,bugbench_gpt-oss-20b_sampled:test_small" \
  --embed_model_name voyage-code-3 --embed_mode diff --diff_context_lines 0 --diff_edits_only \
  --knn_k 20 \
  --print_generated_k 2 --print_pool_k 2 --max_print_chars 2000 \
  --outdir ./knn_mix_plots

python -m examples.bugs_refactor.analyze_selfplay_knn_mix \
  --single_ckpt "$HOME/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_90/actor_merged" \
  --base_tokenizer "Qwen/Qwen2.5-Coder-7B-Instruct" \
  --eval_dataset bigcodebench --eval_split test_small --n_eval_tasks 128 --eval_seed 123 \
  --pool_datasets "bugbench:test_small,bugbench_human:test_small,bugbench_base:test_small,bugbench_qwen7b_sampled:test_small,bugbench_gpt-oss-20b_sampled:test_small" \
  --embed_model_name voyage-code-3 --embed_mode diff --diff_context_lines 0 --diff_edits_only \
  --knn_k 20 \
  --print_generated_k 2 --print_pool_k 2 --max_print_chars 2000 \
  --outdir ./knn_mix_plots

Single ckpt:
python -m examples.bugs_refactor.analyze_selfplay_knn_mix \
  --single_ckpt "$HOME/rllm/checkpoints/.../global_step_90/actor_merged" \
  ...same flags...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# --- rllm / your codebase imports ---
from rllm.data.dataset import DatasetRegistry
from rllm.rewards.reward_fn import code_reward_fn

from examples.bugs.prompts import _build_bug_generator_prompt
from examples.bugs_refactor.components import BugGenerator, BugGeneratorConfig
from examples.bugs_refactor.utils import (
    _get_problem,
    _get_reference_solution,
    normalize_task_info,
    check_bug_validity,
)

from examples.bugs.code_embedding import (
    CodeEmbeddingConfig,
    CodeEmbedder,
    build_embedding_text_for_bug,
)

# --- vLLM ---
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


# -------------------------
# Helpers
# -------------------------

def parse_dataset_specs_str(spec_str: str) -> List[Tuple[str, str]]:
    """Parse "ds:split,ds2:split2" or "[...]" -> [(ds, split), ...]."""
    if not spec_str:
        return []
    s = spec_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    out: List[Tuple[str, str]] = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            ds, sp = item.split(":", 1)
            out.append((ds.strip(), sp.strip()))
        else:
            out.append((item, "train"))
    return out


def extract_step(ckpt_path: str) -> int:
    m = re.search(r"(global_step|step)[\-_]?(\d+)", ckpt_path)
    return int(m.group(2)) if m else 0


def strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"```python\s*(.*?)\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)\s*```", t, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return t


def _truncate(s: str, n: int) -> str:
    s = s or ""
    if n <= 0:
        return s
    return s if len(s) <= n else (s[:n] + "\n... [truncated]")


def _task_uid(task: Dict[str, Any], fallback: str = "") -> str:
    return str(task.get("task_id") or task.get("uid") or task.get("index") or fallback)


def _task_source(task: Dict[str, Any]) -> str:
    ds = task.get("__source_ds", "")
    sp = task.get("__source_split", "")
    if ds or sp:
        return f"{ds}:{sp}"
    return ""


def _print_divider(title: str) -> None:
    bar = "=" * 32
    print(f"\n{bar} {title} {bar}")


def _print_bug_block(
    *,
    title: str,
    task: Dict[str, Any],
    buggy_code: str,
    correct_code: str,
    emb_text: Optional[str],
    max_chars: int,
    valid_flag: Optional[bool] = None,
) -> None:
    uid = _task_uid(task, fallback="(no-id)")
    src = _task_source(task)
    prob = _get_problem(task) or ""
    print(f"\n--- {title} ---")
    print(f"task_id: {uid}   source: {src}")
    if valid_flag is not None:
        print(f"valid_bug: {bool(valid_flag)}")
    print("\n[Problem]")
    print(_truncate(prob, max_chars))
    print("\n[Correct code]")
    print(_truncate(correct_code, max_chars))
    print("\n[Buggy code]")
    print(_truncate(buggy_code, max_chars))
    if emb_text is not None:
        print("\n[Embedding text fed to embedder]")
        print(_truncate(emb_text, max_chars))


def build_bug_generator_prompt_with_examples(
    task: Dict[str, Any],
    generator_system_prompt: Optional[str],
    example_bugs: Optional[List[Dict[str, str]]],
    n_example_bugs: int,
) -> List[Dict[str, str]]:
    problem = _get_problem(task)
    correct_code = _get_reference_solution(task)
    if not correct_code:
        raise KeyError("Task missing reference_solution/canonical_solution required for bug generation.")
    prompt = _build_bug_generator_prompt(problem, correct_code)

    dummy = BugGenerator(
        rollout_engine=None,
        config=BugGeneratorConfig(
            system_prompt=generator_system_prompt,
            example_bugs=example_bugs,
            n_example_bugs=int(n_example_bugs),
        ),
    )
    example_section = dummy._format_example_bugs()
    if example_section:
        problem_marker = "\nProblem:\n"
        if problem_marker in prompt:
            idx = prompt.find(problem_marker)
            prompt = prompt[:idx] + example_section + prompt[idx:]
        else:
            prompt = example_section + prompt

    messages: List[Dict[str, str]] = []
    if generator_system_prompt:
        messages.append({"role": "system", "content": generator_system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _keep_edit_lines_only(patch_text: str) -> str:
    out: List[str] = []
    for ln in (patch_text or "").splitlines():
        if ln.startswith(("---", "+++", "@@")):
            continue
        if ln.startswith("+") and not ln.startswith("+++"):
            out.append(ln)
        elif ln.startswith("-") and not ln.startswith("---"):
            out.append(ln)
    return "\n".join(out).strip()


def maybe_monkeypatch_edit_only_diff(enable: bool) -> None:
    if not enable:
        return
    import examples.bugs.code_embedding as ce  # type: ignore
    if getattr(ce, "_EDIT_ONLY_PATCHED", False):
        return

    orig = ce._unified_diff_text

    def patched_unified_diff_text(correct_code: str, buggy_code: str, context_lines: int = 3) -> str:
        full = orig(correct_code, buggy_code, context_lines=context_lines)
        slim = _keep_edit_lines_only(full)
        return slim if slim.strip() else full

    ce._unified_diff_text = patched_unified_diff_text  # type: ignore
    ce._EDIT_ONLY_PATCHED = True  # type: ignore
    print("[Embed] Enabled edit-lines-only diff embedding (monkeypatched _unified_diff_text).")


# -------------------------
# Combined pool building + KNN
# -------------------------

def load_tasks_from_specs(specs: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for ds_name, split in specs:
        ds = DatasetRegistry.load_dataset(ds_name, split)
        if ds is None:
            raise ValueError(f"Dataset not found: {ds_name}:{split}")
        for t in list(ds.get_data()):
            if isinstance(t, dict):
                t = dict(t)
                t["__source_ds"] = ds_name
                t["__source_split"] = split
            tasks.append(t)
    return tasks


def build_combined_pool(
    *,
    pool_specs_str: str,
    embedder: CodeEmbedder,
    max_print_chars: int,
    print_pool_k: int,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[str]]:
    """
    Returns:
      - pool_embs: (N, D) float32, L2-normalized
      - pool_meta: list[dict] with {task_id, source, ...}
      - pool_sources: stable list of unique sources encountered (sorted)
    """
    specs = parse_dataset_specs_str(pool_specs_str)
    tasks = load_tasks_from_specs(specs)

    cfg = embedder.config

    texts: List[str] = []
    meta: List[Dict[str, Any]] = []

    for i, t in enumerate(tasks):
        problem = (_get_problem(t) or "").strip()
        buggy = (t.get("buggy_solution") or t.get("buggy") or t.get("buggy_code") or "").strip()
        if not buggy:
            continue
        correct = (_get_reference_solution(t) or "").strip()

        emb_text = build_embedding_text_for_bug(
            problem=problem,
            buggy_code=buggy,
            correct_code=correct or None,
            cfg=cfg,
        )
        src = f"{t.get('__source_ds','')}:{t.get('__source_split','')}"
        tid = _task_uid(t, fallback=str(i))

        texts.append(emb_text)
        meta.append(
            {
                "task_id": tid,
                "source": src,
                "source_ds": t.get("__source_ds", ""),
                "source_split": t.get("__source_split", ""),
                "problem_preview": _truncate(problem, 200),
                "bug_preview": _truncate(buggy, 200),
                "embedding_text": _truncate(emb_text, max_print_chars),
            }
        )

    if not texts:
        raise RuntimeError("Combined pool: no buggy solutions found.")

    print(f"[Pool] Embedding combined pool: {len(texts)} items from {pool_specs_str}")
    embs = embedder.embed(texts, input_type="document").astype(np.float32)

    # L2 normalize for cosine = dot
    denom = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
    embs = embs / denom

    sources = sorted({m["source"] for m in meta if m.get("source")})
    if print_pool_k and print_pool_k > 0:
        _print_divider(f"POOL EXAMPLES: combined (k={print_pool_k})")
        for j in range(min(print_pool_k, len(meta))):
            md = meta[j]
            print(f"\n--- combined pool item {j} ---")
            print(f"task_id: {md.get('task_id')}")
            print(f"source: {md.get('source')}")
            print("\n[Problem preview]")
            print(md.get("problem_preview", ""))
            print("\n[Bug preview]")
            print(md.get("bug_preview", ""))
            print("\n[Embedding text (truncated)]")
            print(md.get("embedding_text", ""))

    print(f"[Pool] Combined pool size={len(meta)}  unique_sources={len(sources)}")
    return embs, meta, sources


def knn_source_mix_for_queries(
    *,
    query_embs: np.ndarray,              # (B, D) L2-normalized
    query_task_ids: List[str],           # length B
    pool_embs: np.ndarray,               # (N, D) L2-normalized
    pool_meta: List[Dict[str, Any]],     # length N
    sources: List[str],                  # stable ordering
    k: int,
    exclude_same_task: bool,
) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    """
    For each query:
      - retrieve top-K neighbors (by cosine)
      - excluding any pool items with same task_id (if exclude_same_task)
      - return:
        * frac_by_source dict
        * debug meta: neighbors (task_id, source, cosine)
    """
    assert query_embs.ndim == 2 and pool_embs.ndim == 2
    B = query_embs.shape[0]
    N = pool_embs.shape[0]

    # cosine via dot product
    sims = query_embs @ pool_embs.T  # (B, N)

    frac_list: List[Dict[str, float]] = []
    dbg_list: List[Dict[str, Any]] = []

    # pre-extract pool task_ids + sources for speed
    pool_task_ids = [m.get("task_id", "") for m in pool_meta]
    pool_sources = [m.get("source", "") for m in pool_meta]
    source_to_idx = {s: i for i, s in enumerate(sources)}

    for i in range(B):
        qtid = query_task_ids[i]
        row = sims[i]

        # get a candidate set larger than k to allow filtering
        # (safe default: 10*k, capped by N)
        cand = min(N, max(k * 10, k + 50))
        idx_part = np.argpartition(-row, cand - 1)[:cand]
        idx_sorted = idx_part[np.argsort(-row[idx_part])]

        chosen: List[int] = []
        for j in idx_sorted:
            if exclude_same_task and pool_task_ids[j] == qtid:
                continue
            chosen.append(int(j))
            if len(chosen) >= k:
                break

        # if pool is small or task filtering is heavy, you may get <k neighbors
        counts = np.zeros(len(sources), dtype=np.int32)
        neigh: List[Dict[str, Any]] = []
        for j in chosen:
            src = pool_sources[j]
            if src in source_to_idx:
                counts[source_to_idx[src]] += 1
            neigh.append(
                {
                    "pool_index": j,
                    "task_id": pool_task_ids[j],
                    "source": src,
                    "cosine": float(row[j]),
                }
            )

        denom = max(1, len(chosen))
        frac = {sources[s]: float(counts[s]) / float(denom) for s in range(len(sources))}
        frac_list.append(frac)
        dbg_list.append(
            {
                "query_task_id": qtid,
                "k_requested": int(k),
                "k_returned": int(len(chosen)),
                "neighbors": neigh,
            }
        )

    return frac_list, dbg_list


def summarize_source_fracs(frac_list: List[Dict[str, float]], sources: List[str]) -> Dict[str, Any]:
    """
    Returns mean + std over examples for each source.
    Also returns an overall entropy of the mean distribution.
    """
    if not frac_list:
        return {"n": 0, "mean": {}, "std": {}, "entropy_mean": float("nan")}

    M = len(frac_list)
    mat = np.zeros((M, len(sources)), dtype=np.float32)
    for i, fr in enumerate(frac_list):
        for j, s in enumerate(sources):
            mat[i, j] = float(fr.get(s, 0.0))

    mean = mat.mean(axis=0)
    std = mat.std(axis=0)

    # entropy of mean distribution (add eps to avoid log(0))
    p = mean + 1e-12
    p = p / p.sum()
    ent = float(-(p * np.log(p)).sum())

    return {
        "n": int(M),
        "mean": {sources[i]: float(mean[i]) for i in range(len(sources))},
        "std": {sources[i]: float(std[i]) for i in range(len(sources))},
        "entropy_mean": ent,
    }


# -------------------------
# Single-ckpt runner
# -------------------------

def run_single_ckpt(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.outdir, exist_ok=True)
    maybe_monkeypatch_edit_only_diff(bool(args.diff_edits_only))

    # Eval tasks
    eval_ds = DatasetRegistry.load_dataset(args.eval_dataset, args.eval_split)
    if eval_ds is None:
        raise ValueError(f"Eval dataset not found: {args.eval_dataset}:{args.eval_split}")
    all_eval = list(eval_ds.get_data())
    rng = random.Random(args.eval_seed)
    idx = list(range(len(all_eval)))
    rng.shuffle(idx)
    eval_tasks = [all_eval[i] for i in idx[: args.n_eval_tasks]]
    print(f"[Eval] {args.eval_dataset}:{args.eval_split} -> using {len(eval_tasks)} tasks (seed={args.eval_seed})")

    # (Optional) few-shot example bugs for prompt conditioning
    example_bugs: Optional[List[Dict[str, str]]] = None
    if args.n_example_bugs > 0 and args.example_bugs_datasets:
        ex_specs = parse_dataset_specs_str(args.example_bugs_datasets)
        ex_tasks = load_tasks_from_specs(ex_specs)
        example_bugs = []
        for t in ex_tasks:
            prob = (_get_problem(t) or "").strip()
            cor = (_get_reference_solution(t) or "").strip()
            bug = (t.get("buggy_solution") or t.get("buggy") or t.get("buggy_code") or "").strip()
            if bug:
                example_bugs.append({"problem": prob, "correct_code": cor, "buggy_code": bug})
            if len(example_bugs) >= args.n_example_bugs:
                break
        print(f"[Examples] Using {len(example_bugs)} example bugs for prompt conditioning")

    generator_system_prompt = None  # keep None to match your earlier runs

    # Embedder config (must match how you want to represent a bug)
    emb_cfg = CodeEmbeddingConfig(
        enabled=True,
        reward_weight=1.0,
        model_name=str(args.embed_model_name),
        embed_mode=str(args.embed_mode),
        include_problem=bool(args.embed_include_problem),
        top_k=int(args.knn_k),
    )
    if hasattr(emb_cfg, "diff_context_lines"):
        emb_cfg.diff_context_lines = int(args.diff_context_lines)

    embedder = CodeEmbedder(emb_cfg)

    # Build combined pool once per ckpt process (small enough for test_small; ok for larger too)
    pool_embs, pool_meta, sources = build_combined_pool(
        pool_specs_str=args.pool_datasets,
        embedder=embedder,
        max_print_chars=int(args.max_print_chars),
        print_pool_k=int(args.print_pool_k),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_tokenizer, trust_remote_code=True)

    step = extract_step(args.single_ckpt)
    ckpt = args.single_ckpt
    print(f"\n=== [SINGLE CKPT] step={step} path={ckpt} ===")

    llm = LLM(
        model=ckpt,
        tokenizer=args.base_tokenizer,
        tensor_parallel_size=int(args.tp),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_mem_util),
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        max_tokens=int(args.max_new_tokens),
    )

    prompts: List[str] = []
    for t in eval_tasks:
        messages = build_bug_generator_prompt_with_examples(
            t,
            generator_system_prompt=generator_system_prompt,
            example_bugs=example_bugs,
            n_example_bugs=args.n_example_bugs,
        )
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_str)

    outs = llm.generate(prompts, sp)

    buggy_codes: List[str] = []
    raw_generations: List[str] = []
    for o in outs:
        txt = o.outputs[0].text if o.outputs else ""
        raw_generations.append(txt)
        buggy_codes.append(strip_code_fences(txt))

    # Optional validity filtering
    kept_tasks: List[Dict[str, Any]] = []
    kept_bugs: List[str] = []
    valid_flags: List[bool] = []

    if args.filter_valid_bugs:
        for t, bug in zip(eval_tasks, buggy_codes):
            task_info = normalize_task_info(t)
            try:
                ro = code_reward_fn(task_info=task_info, action=bug)
            except Exception as e:
                ro = type("Tmp", (), {"metadata": {"error": str(e)}, "is_correct": False})()
            bug_meta = getattr(ro, "metadata", {}) or {}
            bug_valid, _ = check_bug_validity(
                bug_meta=bug_meta,
                bug_reward_output=ro,
                compile_errors_invalid=True,
            )
            valid_flags.append(bool(bug_valid))
            if bug_valid:
                kept_tasks.append(t)
                kept_bugs.append(bug)
        print(f"[Validity] kept {len(kept_bugs)}/{len(buggy_codes)} valid bugs")
    else:
        kept_tasks = list(eval_tasks)
        kept_bugs = list(buggy_codes)
        valid_flags = [True] * len(kept_bugs)

    # Print generated examples
    if args.print_generated_k and int(args.print_generated_k) > 0:
        _print_divider(f"GENERATED BUGS (k={args.print_generated_k})")
        k = min(int(args.print_generated_k), len(eval_tasks))
        for i in range(k):
            t = eval_tasks[i]
            correct = _get_reference_solution(t) or ""
            bug = buggy_codes[i] if i < len(buggy_codes) else ""
            emb_text = build_embedding_text_for_bug(
                problem=_get_problem(t) or "",
                buggy_code=bug,
                correct_code=correct or None,
                cfg=embedder.config,
            )
            _print_bug_block(
                title=f"generated ex{i}",
                task=t,
                buggy_code=bug,
                correct_code=correct,
                emb_text=emb_text,
                max_chars=int(args.max_print_chars),
                valid_flag=(valid_flags[i] if i < len(valid_flags) else None),
            )
            if args.print_raw_generation:
                print("\n[Raw model output before fence stripping]")
                print(_truncate(raw_generations[i] if i < len(raw_generations) else "", int(args.max_print_chars)))

    if len(kept_bugs) == 0:
        row = {"step": step, "ckpt": ckpt, "n_valid": 0, "sources": sources, "knn": {}}
        row_path = os.path.join(args.outdir, f"row_step{step}.json")
        with open(row_path, "w") as f:
            json.dump(row, f, indent=2)
        print(f"[Saved] row summary -> {row_path}")
        return row

    # Embed generated bugs (same formatting as pool)
    texts: List[str] = []
    q_task_ids: List[str] = []
    for t, bug in zip(kept_tasks, kept_bugs):
        problem = (_get_problem(t) or "").strip()
        correct = (_get_reference_solution(t) or "").strip()
        emb_text = build_embedding_text_for_bug(
            problem=problem,
            buggy_code=bug,
            correct_code=correct or None,
            cfg=embedder.config,
        )
        texts.append(emb_text)
        q_task_ids.append(_task_uid(t, fallback=""))

    q_embs = embedder.embed(texts, input_type="document").astype(np.float32)
    q_embs = q_embs / (np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-12)

    # KNN source mix
    frac_list, dbg_list = knn_source_mix_for_queries(
        query_embs=q_embs,
        query_task_ids=q_task_ids,
        pool_embs=pool_embs,
        pool_meta=pool_meta,
        sources=sources,
        k=int(args.knn_k),
        exclude_same_task=bool(args.exclude_same_task),
    )

    summ = summarize_source_fracs(frac_list, sources)

    # Save per-example debug info optionally
    raw = {
        "step": int(step),
        "ckpt": ckpt,
        "n_valid": int(len(kept_bugs)),
        "sources": sources,
        "knn_k": int(args.knn_k),
        "exclude_same_task": bool(args.exclude_same_task),
        "summary": summ,
    }
    if args.save_neighbor_meta:
        raw["per_example"] = {
            "query_task_ids": q_task_ids,
            "frac_by_source": frac_list,
            "neighbors": dbg_list,
        }

    raw_path = os.path.join(args.outdir, f"scores_step{step}.json")
    with open(raw_path, "w") as f:
        json.dump(raw, f)
    print(f"[Saved] raw knn mix -> {raw_path}")

    row = {
        "step": int(step),
        "ckpt": ckpt,
        "n_valid": int(len(kept_bugs)),
        "sources": sources,
        "knn": summ,
    }
    row_path = os.path.join(args.outdir, f"row_step{step}.json")
    with open(row_path, "w") as f:
        json.dump(row, f, indent=2)
    print(f"[Saved] row summary -> {row_path}")

    # Human-readable
    print(f"[Stats] entropy(mean_source_mix)={summ['entropy_mean']:.4f}  n={summ['n']}")
    top = sorted(summ["mean"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    print("[Stats] top sources by mean neighbor fraction:")
    for s, v in top:
        print(f"  {s:40s}  {v:.3f}")

    return row


# -------------------------
# Multi-ckpt driver
# -------------------------

def list_ckpts_from_glob(ckpt_glob: str) -> List[str]:
    ckpts = sorted(glob.glob(ckpt_glob))
    if not ckpts:
        raise ValueError(f"No checkpoints matched: {ckpt_glob}")
    return sorted(ckpts, key=extract_step)


def run_all_ckpts_via_subprocess(args: argparse.Namespace) -> None:
    os.makedirs(args.outdir, exist_ok=True)

    ckpts = list_ckpts_from_glob(args.ckpt_glob)
    print(f"[CKPTS] Matched {len(ckpts)} checkpoints")
    for c in ckpts[: min(12, len(ckpts))]:
        print(f"  - {c}")
    if len(ckpts) > 12:
        print("  ...")

    results: List[Dict[str, Any]] = []
    for ckpt in ckpts:
        step = extract_step(ckpt)
        cmd = [
            sys.executable, "-m", "examples.bugs_refactor.analyze_selfplay_knn_mix",
            "--single_ckpt", ckpt,
            "--outdir", args.outdir,
            "--base_tokenizer", args.base_tokenizer,
            "--tp", str(args.tp),
            "--max_model_len", str(args.max_model_len),
            "--gpu_mem_util", str(args.gpu_mem_util),
            "--temperature", str(args.temperature),
            "--top_p", str(args.top_p),
            "--max_new_tokens", str(args.max_new_tokens),
            "--eval_dataset", args.eval_dataset,
            "--eval_split", args.eval_split,
            "--n_eval_tasks", str(args.n_eval_tasks),
            "--eval_seed", str(args.eval_seed),
            "--example_bugs_datasets", args.example_bugs_datasets or "",
            "--n_example_bugs", str(args.n_example_bugs),
            "--pool_datasets", args.pool_datasets,
            "--embed_model_name", args.embed_model_name,
            "--embed_mode", args.embed_mode,
            "--diff_context_lines", str(args.diff_context_lines),
            "--knn_k", str(args.knn_k),
            "--max_print_chars", str(args.max_print_chars),
            "--print_generated_k", str(args.print_generated_k),
            "--print_pool_k", str(args.print_pool_k),
        ]
        if args.embed_include_problem:
            cmd.append("--embed_include_problem")
        if args.filter_valid_bugs:
            cmd.append("--filter_valid_bugs")
        if args.diff_edits_only:
            cmd.append("--diff_edits_only")
        if args.exclude_same_task:
            cmd.append("--exclude_same_task")
        if args.save_neighbor_meta:
            cmd.append("--save_neighbor_meta")
        if args.print_raw_generation:
            cmd.append("--print_raw_generation")

        print(f"\n[Subprocess] step={step} ckpt={ckpt}\n  {' '.join(cmd)}")
        t0 = time.time()
        r = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"[Warn] Subprocess failed for step={step} (rc={r.returncode}); skipping.")
            continue

        row_path = os.path.join(args.outdir, f"row_step{step}.json")
        if os.path.exists(row_path):
            with open(row_path) as f:
                row = json.load(f)
            row["wall_time_sec"] = dt
            results.append(row)

    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] summary -> {summary_path}")

    if not results:
        print("[Warn] No results to plot.")
        return

    results = sorted(results, key=lambda d: int(d.get("step", 0)))
    steps = [int(r["step"]) for r in results]

    # union of sources across rows (stable order)
    all_sources = sorted({s for r in results for s in (r.get("sources") or [])})

    # build matrix: step x source -> mean frac (missing -> 0)
    mat = np.zeros((len(results), len(all_sources)), dtype=np.float32)
    for i, r in enumerate(results):
        mean = (r.get("knn") or {}).get("mean", {}) or {}
        for j, s in enumerate(all_sources):
            mat[i, j] = float(mean.get(s, 0.0))

    # Plot stacked area: neighbor-source mix over steps
    plt.figure(figsize=(10, 5))
    plt.stackplot(steps, mat.T, labels=all_sources)
    plt.xlabel("training step")
    plt.ylabel(f"mean neighbor fraction (K={args.knn_k})")
    plt.title("Self-play drift: KNN neighbor source mix")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "knn_source_mix.png")
    plt.savefig(fig_path, dpi=200)
    print(f"[Saved] plot -> {fig_path}")

    # Also save a simple CSV-like JSON for quick inspection
    mix_path = os.path.join(args.outdir, "knn_source_mix_table.json")
    table = []
    for i, step in enumerate(steps):
        row = {"step": int(step)}
        for j, s in enumerate(all_sources):
            row[s] = float(mat[i, j])
        table.append(row)
    with open(mix_path, "w") as f:
        json.dump(table, f, indent=2)
    print(f"[Saved] table -> {mix_path}")


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    # Multi-ckpt mode
    ap.add_argument("--ckpt_glob", type=str, default="", help="Glob for checkpoint dirs (.../global_step_*/actor_merged)")
    ap.add_argument("--single_ckpt", type=str, default="", help="Run exactly one checkpoint (used by subprocess driver)")

    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--base_tokenizer", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)

    # Generation
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=512)

    # Eval tasks
    ap.add_argument("--eval_dataset", type=str, default="bigcodebench")
    ap.add_argument("--eval_split", type=str, default="train")
    ap.add_argument("--n_eval_tasks", type=int, default=128)
    ap.add_argument("--eval_seed", type=int, default=123)

    # Optional example bugs (few-shot)
    ap.add_argument("--example_bugs_datasets", type=str, default="", help='e.g. "bugbench_human:train"')
    ap.add_argument("--n_example_bugs", type=int, default=0)

    # Validity filter
    ap.add_argument("--filter_valid_bugs", action="store_true")

    # Combined pool datasets (THIS IS THE KEY FLAG)
    ap.add_argument(
        "--pool_datasets",
        type=str,
        required=True,
        help='e.g. "bugbench_human:test_small,bugbench_base:test_small,bugbench_qwen7b_sampled:test_small,bugbench_gpt-oss-20b_sampled:test_small,bugbench_adversarial:test_small"',
    )

    # Embedding
    ap.add_argument("--embed_model_name", type=str, default="voyage-code-3")
    ap.add_argument("--embed_mode", type=str, default="diff", choices=["diff", "buggy"])
    ap.add_argument("--embed_include_problem", action="store_true")
    ap.add_argument("--diff_context_lines", type=int, default=3)
    ap.add_argument("--diff_edits_only", action="store_true")

    # KNN
    ap.add_argument("--knn_k", type=int, default=20)
    ap.add_argument("--exclude_same_task", action="store_true", help="Exclude any neighbors with the same task_id as the query")

    # Debug / printing
    ap.add_argument("--max_print_chars", type=int, default=2000)
    ap.add_argument("--print_generated_k", type=int, default=0)
    ap.add_argument("--print_raw_generation", action="store_true")
    ap.add_argument("--print_pool_k", type=int, default=0)
    ap.add_argument("--save_neighbor_meta", action="store_true", help="Save per-example neighbor lists/histograms into scores_step*.json")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Default behavior: exclude same-task neighbors unless you explicitly opt out
    if not args.exclude_same_task:
        # If user forgets to pass it, turn it on by default (matches your intended metric)
        args.exclude_same_task = True

    if args.single_ckpt:
        run_single_ckpt(args)
        return

    if not args.ckpt_glob:
        raise ValueError("Provide either --single_ckpt or --ckpt_glob")

    run_all_ckpts_via_subprocess(args)


if __name__ == "__main__":
    main()
