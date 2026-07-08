#!/usr/bin/env python3
"""
examples/bugs_refactor/analyze_selfplay_drift.py

Measure distribution shift in self-play by tracking:
  (A) cosine similarity of generated bug to a TARGET bug pool
  (B) cosine similarity of generated bug to a SYNTHETIC bug pool
  (C) margin = (A) - (B)  (optional; enables "relative" drift)

Key fixes / changes:
  1) Avoid vLLM OOM across checkpoints by running EACH checkpoint in a fresh subprocess.
     - Parent process enumerates ckpts and spawns:  python -m ... --single_ckpt <ckpt>
  2) Report *cosine* similarities directly (avg_cosine_target / avg_cosine_negative),
     instead of the normalized score in [0,1] (which is (cos+1)/2 or sigmoid(margin)).
  3) Optionally embed "edit-lines-only" diffs to reduce inflated similarity from shared context:
     - keep only true +/- lines (drop ---/+++/@@ headers)
  4) Optionally compute margin by using synthetic pool as negative_pool in KNNBugSimilarity.

NEW: bug printing / inspection
  - --print_generated_k: print the first K generated bugs (problem/correct/buggy + embedding text).
  - --print_pool_k: print K example items from each pool (target/synthetic), including their bug text.
  - --print_neighbors already prints neighbor task_ids; with --save_neighbor_meta it also writes full per-example neighbor meta.
  - Pool metadata now includes source dataset/split + (optionally) fuller previews.

Example:
python -m examples.bugs_refactor.analyze_selfplay_drift \
    --ckpt_glob "$HOME/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_*/actor_merged" \
    --base_tokenizer "Qwen/Qwen2.5-Coder-7B-Instruct" \
    --eval_dataset bigcodebench --eval_split test_small --n_eval_tasks 128 --eval_seed 123 \
    --target_pool_datasets "bugbench:test_small" \
    --synthetic_pool_datasets "bugbench_base:test_small" \
    --embed_model_name voyage-code-3 --embed_mode diff \
    --diff_context_lines 0 --diff_edits_only --use_margin \
    --print_generated_k 3 --print_pool_k 3 \
    --outdir ./drift_plots

python -m examples.bugs_refactor.analyze_selfplay_drift \
  --ckpt_glob "$HOME/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_90/actor_merged" \
  --base_tokenizer "Qwen/Qwen2.5-Coder-7B-Instruct" \
  --eval_dataset bigcodebench --eval_split test_small --n_eval_tasks 128 --eval_seed 123 \
  --target_pool_datasets "bugbench_human:test_small" \
  --synthetic_pool_datasets "bugbench_base:test_small" \
  --embed_model_name voyage-code-3 --embed_mode diff --diff_context_lines 0 --diff_edits_only \
  --use_margin \
  --print_generated_k 3 --print_pool_k 2 --max_print_chars 2000 \
  --outdir ./drift_plots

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
    KNNBugSimilarity,
    ReferencePool,
    build_embedding_text_for_bug,  # uses the same internal formatting
)

# --- vLLM ---
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


# -------------------------
# Helpers
# -------------------------

def parse_dataset_specs_str(spec_str: str) -> List[Tuple[str, str]]:
    """
    Parse "ds1:split1,ds2:split2" or "[ds1:split1,ds2:split2]" -> [(ds1, split1), ...]
    """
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


def load_tasks_from_specs(
    specs: List[Tuple[str, str]],
    limit: Optional[int] = None,
    seed: int = 0
) -> List[Dict[str, Any]]:
    """
    Load tasks from DatasetRegistry and annotate each task with a source dataset/split.
    This helps when different datasets share task_ids.
    """
    tasks: List[Dict[str, Any]] = []
    for ds_name, split in specs:
        ds = DatasetRegistry.load_dataset(ds_name, split)
        if ds is None:
            raise ValueError(f"Dataset not found: {ds_name}:{split}")
        for t in list(ds.get_data()):
            if isinstance(t, dict):
                t = dict(t)  # shallow copy so we don't mutate shared objects
                t["__source_ds"] = ds_name
                t["__source_split"] = split
            tasks.append(t)
    if limit is not None and limit > 0 and len(tasks) > limit:
        rng = random.Random(seed)
        idx = list(range(len(tasks)))
        rng.shuffle(idx)
        tasks = [tasks[i] for i in idx[:limit]]
    return tasks


def extract_step(ckpt_path: str) -> int:
    """
    Extract int step from ".../global_step_80" or ".../step_80" etc.
    Falls back to 0 if missing.
    """
    m = re.search(r"(global_step|step)[\-_]?(\d+)", ckpt_path)
    return int(m.group(2)) if m else 0


def strip_code_fences(text: str) -> str:
    """
    If model returns ```python ... ``` or ``` ... ```, extract inner.
    Otherwise return as-is.
    """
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
    """
    Reproduce BugGenerator.generate_bug() prompt formatting, but return messages.
    Uses BugGeneratorConfig/_format_example_bugs for consistency.
    """
    problem = _get_problem(task)
    correct_code = _get_reference_solution(task)
    if not correct_code:
        raise KeyError("Task missing reference_solution/canonical_solution required for bug generation.")

    prompt = _build_bug_generator_prompt(problem, correct_code)

    dummy = BugGenerator(
        rollout_engine=None,  # not used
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


def score_batch_with_meta(
    *,
    tasks: List[Dict[str, Any]],
    buggy_codes: List[str],
    scorer: KNNBugSimilarity,
    top_k: int,
) -> Tuple[List[float], List[Dict[str, Any]]]:
    """
    For each (task, buggy_code), return:
      - normalized score (score_norm)
      - meta dict (includes avg_cosine_target, optional avg_cosine_negative, margin, top-k ids)
    """
    scores: List[float] = []
    metas: List[Dict[str, Any]] = []
    for task, buggy_code in zip(tasks, buggy_codes):
        problem = _get_problem(task)
        correct = _get_reference_solution(task) or None
        s01, meta = scorer.score_similarity(problem, buggy_code, correct_code=correct, top_k=top_k)
        scores.append(float(s01))
        metas.append(meta)
    return scores, metas


def _keep_edit_lines_only(patch_text: str) -> str:
    """
    Keep only true +/- lines; drop diff headers and hunk markers.
    """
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
    """
    Monkeypatch examples.bugs.code_embedding._unified_diff_text so that when embed_mode=diff,
    the diff text contains only edit lines (+/-) rather than context+headers.
    """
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


def summarize_arr(arr: np.ndarray, ci: str, qlo: float, qhi: float) -> Dict[str, float]:
    if arr is None or len(arr) == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "n": 0.0, "err_lo": 0.0, "err_hi": 0.0}

    outd = {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "n": float(len(arr)),
    }
    if ci == "sem":
        sem = float(np.std(arr) / max(1.0, np.sqrt(len(arr))))
        outd["err_lo"] = sem
        outd["err_hi"] = sem
    elif ci == "quantile":
        lo = float(np.quantile(arr, qlo))
        hi = float(np.quantile(arr, qhi))
        m = outd["mean"]
        outd["err_lo"] = float(m - lo)
        outd["err_hi"] = float(hi - m)
    else:
        outd["err_lo"] = 0.0
        outd["err_hi"] = 0.0
    return outd


def build_reference_pool_from_tasks_verbose(
    *,
    tasks: List[Dict[str, Any]],
    embedder: CodeEmbedder,
    top_k: int,
    pool_name: str,
    save_to_outdir_prefix: Optional[str],
    print_pool_k: int,
    max_print_chars: int,
) -> ReferencePool:
    """
    Build a ReferencePool *in this script* so we can store/print the exact bugs being embedded.

    Metadata includes:
      - task_id
      - source_ds/source_split
      - problem_preview/bug_preview/correct_preview
      - (optionally) full-ish fields truncated to max_print_chars
      - embed_mode/include_problem/diff knobs, and the constructed embedding_text (truncated)
    """
    cfg = embedder.config
    print(f"[Pool] Building {pool_name} pool from {len(tasks)} tasks...")

    # Use same text construction as the reward code (via build_embedding_text_for_bug).
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []

    for i, task in enumerate(tasks):
        problem = (_get_problem(task) or "").strip()
        buggy = (task.get("buggy_solution") or task.get("buggy") or task.get("buggy_code") or "").strip()
        if not buggy:
            continue
        correct = (_get_reference_solution(task) or "").strip()

        emb_text = build_embedding_text_for_bug(
            problem=problem,
            buggy_code=buggy,
            correct_code=correct or None,
            cfg=cfg,
        )

        texts.append(emb_text)
        metas.append(
            {
                "task_id": _task_uid(task, fallback=str(i)),
                "source_ds": task.get("__source_ds", ""),
                "source_split": task.get("__source_split", ""),
                "embed_mode": cfg.embed_mode,
                "include_problem": bool(getattr(cfg, "include_problem", False)),
                "diff_context_lines": int(getattr(cfg, "diff_context_lines", 0)),
                "problem_preview": _truncate(problem, 200),
                "bug_preview": _truncate(buggy, 200),
                "correct_preview": _truncate(correct, 200),
                # more inspectable fields (still truncated)
                "problem": _truncate(problem, max_print_chars),
                "buggy_code": _truncate(buggy, max_print_chars),
                "correct_code": _truncate(correct, max_print_chars),
                "embedding_text": _truncate(emb_text, max_print_chars),
                "has_reference": bool(correct.strip()),
            }
        )

    pool = ReferencePool()
    if not texts:
        print(f"[Pool]  No valid buggy solutions found for {pool_name} pool.")
        return pool

    print(f"[Pool]  Embedding {len(texts)} items for {pool_name} pool...")
    embs = embedder.embed(texts, input_type="document")
    for emb, meta in zip(embs, metas):
        pool.add(emb, meta)

    print(f"[Pool]  Built {pool_name} pool with {len(pool)} references")

    if save_to_outdir_prefix:
        pool.save(save_to_outdir_prefix)
        print(f"[Pool]  Saved {pool_name} pool -> {save_to_outdir_prefix}_embeddings.npy / {save_to_outdir_prefix}_metadata.json")

    if print_pool_k and print_pool_k > 0:
        _print_divider(f"POOL EXAMPLES: {pool_name} (k={print_pool_k})")
        k = min(int(print_pool_k), len(pool))
        for j in range(k):
            md = pool.metadata[j]
            # Reconstruct a readable block from metadata
            print(f"\n--- {pool_name} pool item {j} ---")
            print(f"task_id: {md.get('task_id','')}")
            print(f"source: {md.get('source_ds','')}:{md.get('source_split','')}")
            print(f"embed_mode: {md.get('embed_mode')}  include_problem: {md.get('include_problem')}")
            print("\n[Problem]")
            print(md.get("problem", ""))
            print("\n[Correct code]")
            print(md.get("correct_code", ""))
            print("\n[Buggy code]")
            print(md.get("buggy_code", ""))
            print("\n[Embedding text fed to embedder]")
            print(md.get("embedding_text", ""))

    return pool


# -------------------------
# Single-ckpt runner
# -------------------------

def run_single_ckpt(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.outdir, exist_ok=True)

    maybe_monkeypatch_edit_only_diff(bool(args.diff_edits_only))

    # Load eval tasks (fixed across ckpts)
    eval_ds = DatasetRegistry.load_dataset(args.eval_dataset, args.eval_split)
    if eval_ds is None:
        raise ValueError(f"Eval dataset not found: {args.eval_dataset}:{args.eval_split}")
    all_eval = list(eval_ds.get_data())
    rng = random.Random(args.eval_seed)
    idx = list(range(len(all_eval)))
    rng.shuffle(idx)
    eval_tasks = [all_eval[i] for i in idx[: args.n_eval_tasks]]
    print(f"[Eval] {args.eval_dataset}:{args.eval_split} -> using {len(eval_tasks)} tasks (seed={args.eval_seed})")

    # Optional example bugs
    example_bugs: Optional[List[Dict[str, str]]] = None
    if args.n_example_bugs > 0 and args.example_bugs_datasets:
        ex_specs = parse_dataset_specs_str(args.example_bugs_datasets)
        ex_tasks = load_tasks_from_specs(ex_specs, limit=5000, seed=args.eval_seed)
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
        if args.print_example_bugs_k > 0:
            _print_divider(f"PROMPT EXAMPLE BUGS (k={args.print_example_bugs_k})")
            for i in range(min(args.print_example_bugs_k, len(example_bugs))):
                eb = example_bugs[i]
                print(f"\n--- example bug {i} ---")
                print("\n[Problem]")
                print(_truncate(eb.get("problem", ""), args.max_print_chars))
                print("\n[Correct code]")
                print(_truncate(eb.get("correct_code", ""), args.max_print_chars))
                print("\n[Buggy code]")
                print(_truncate(eb.get("buggy_code", ""), args.max_print_chars))

    generator_system_prompt = None  # set if you used one; keep None to match your runs

    # Build/load similarity pools
    emb_cfg = CodeEmbeddingConfig(
        enabled=True,
        reward_weight=1.0,
        model_name=str(args.embed_model_name),
        embed_mode=str(args.embed_mode),
        include_problem=bool(args.embed_include_problem),
        top_k=int(args.top_k),
    )
    # Ensure config respects diff knobs
    if hasattr(emb_cfg, "diff_context_lines"):
        emb_cfg.diff_context_lines = int(args.diff_context_lines)
    # We will use margin only if requested AND we actually provide a negative_pool
    if hasattr(emb_cfg, "use_relative_score"):
        emb_cfg.use_relative_score = bool(args.use_margin)
    if hasattr(emb_cfg, "margin_temperature"):
        emb_cfg.margin_temperature = float(args.margin_temperature)

    embedder = CodeEmbedder(emb_cfg)

    def load_or_build_pool(pool_path: str, pool_specs_str: str, pool_name: str) -> ReferencePool:
        if pool_path:
            pool = ReferencePool.load(pool_path)
            print(f"[Pool] Loaded {pool_name} pool from {pool_path} (n={len(pool)})")
            if args.print_pool_k > 0:
                # We may not have full bug text in metadata if loaded from older files;
                # still print whatever metadata is present.
                _print_divider(f"POOL EXAMPLES (LOADED): {pool_name} (k={args.print_pool_k})")
                for j in range(min(args.print_pool_k, len(pool))):
                    md = pool.metadata[j]
                    print(f"\n--- {pool_name} pool item {j} ---")
                    for key in ["task_id", "source_ds", "source_split", "problem_preview", "correct_preview", "bug_preview", "embedding_text"]:
                        if key in md:
                            print(f"{key}: {md[key] if not isinstance(md[key], str) else _truncate(md[key], args.max_print_chars)}")
            return pool

        specs = parse_dataset_specs_str(pool_specs_str)
        tasks = load_tasks_from_specs(specs, seed=args.eval_seed)
        print(f"[Pool] Building {pool_name} pool from {pool_specs_str} (n_tasks={len(tasks)})")

        save_prefix = None
        if args.save_pools_to_outdir:
            save_prefix = os.path.join(args.outdir, f"{pool_name}_pool")

        # Build verbosely so we store/print bug text.
        pool = build_reference_pool_from_tasks_verbose(
            tasks=tasks,
            embedder=embedder,
            top_k=args.top_k,
            pool_name=pool_name,
            save_to_outdir_prefix=save_prefix,
            print_pool_k=int(args.print_pool_k),
            max_print_chars=int(args.max_print_chars),
        )
        if pool is None or len(pool) == 0:
            raise RuntimeError(f"Built {pool_name} ReferencePool is empty.")
        return pool

    target_pool = load_or_build_pool(args.target_pool_path, args.target_pool_datasets, "target")
    synth_pool = load_or_build_pool(args.synthetic_pool_path, args.synthetic_pool_datasets, "synthetic")

    # Scorers:
    target_abs = KNNBugSimilarity(embedder, target_pool=target_pool, negative_pool=None, top_k=args.top_k)
    synth_abs = KNNBugSimilarity(embedder, target_pool=synth_pool, negative_pool=None, top_k=args.top_k)
    margin_scorer = KNNBugSimilarity(embedder, target_pool=target_pool, negative_pool=synth_pool, top_k=args.top_k)

    # Tokenizer (chat template)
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

    # Build prompts
    prompts: List[str] = []
    prompt_messages_cache: List[List[Dict[str, str]]] = []
    for t in eval_tasks:
        messages = build_bug_generator_prompt_with_examples(
            t,
            generator_system_prompt=generator_system_prompt,
            example_bugs=example_bugs,
            n_example_bugs=args.n_example_bugs,
        )
        prompt_str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt_str)
        prompt_messages_cache.append(messages)

    # Generate bugs (1 per task)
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
            bug_valid, _has_compile_error = check_bug_validity(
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

    # ---- Print generated bugs (requested) ----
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

    # Save generated bug examples (machine-readable)
    if args.save_generated_examples_json and int(args.save_generated_examples_json) > 0:
        k = min(int(args.save_generated_examples_json), len(eval_tasks))
        ex_out: List[Dict[str, Any]] = []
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
            ex_out.append(
                {
                    "i": i,
                    "task_id": _task_uid(t, fallback=str(i)),
                    "source": _task_source(t),
                    "valid": bool(valid_flags[i] if i < len(valid_flags) else True),
                    "problem": _get_problem(t) or "",
                    "correct_code": correct,
                    "buggy_code": bug,
                    "embedding_text": emb_text,
                    "raw_generation": raw_generations[i] if i < len(raw_generations) else "",
                }
            )
        out_path = os.path.join(args.outdir, f"generated_examples_step{step}.json")
        with open(out_path, "w") as f:
            json.dump(ex_out, f, indent=2)
        print(f"[Saved] generated examples -> {out_path}")

    if len(kept_bugs) == 0:
        row = dict(
            step=step,
            ckpt=ckpt,
            n_valid=0,
            target_cos_mean=np.nan,
            synth_cos_mean=np.nan,
            margin_mean=np.nan,
        )
        row_path = os.path.join(args.outdir, f"row_step{step}.json")
        with open(row_path, "w") as f:
            json.dump(row, f, indent=2)
        print(f"[Saved] row summary -> {row_path}")
        return row

    # ---- Similarity scoring ----
    _, target_meta = score_batch_with_meta(tasks=kept_tasks, buggy_codes=kept_bugs, scorer=target_abs, top_k=args.top_k)
    _, synth_meta = score_batch_with_meta(tasks=kept_tasks, buggy_codes=kept_bugs, scorer=synth_abs, top_k=args.top_k)

    target_cos = np.array([m.get("avg_cosine_target", np.nan) for m in target_meta], dtype=np.float32)
    synth_cos = np.array([m.get("avg_cosine_target", np.nan) for m in synth_meta], dtype=np.float32)

    margin = None
    margin_meta = None
    if args.use_margin:
        _, margin_meta = score_batch_with_meta(tasks=kept_tasks, buggy_codes=kept_bugs, scorer=margin_scorer, top_k=args.top_k)
        margin = np.array([m.get("margin", np.nan) for m in (margin_meta or [])], dtype=np.float32)

    # Summaries
    tstats = summarize_arr(target_cos, args.ci, args.qlo, args.qhi)
    sstats = summarize_arr(synth_cos, args.ci, args.qlo, args.qhi)
    mstats = summarize_arr(margin, args.ci, args.qlo, args.qhi) if (margin is not None) else None

    # Save per-example raw info
    raw = {
        "step": step,
        "ckpt": ckpt,
        "n_valid": int(len(kept_bugs)),
        "target_avg_cosines": target_cos.tolist(),
        "synth_avg_cosines": synth_cos.tolist(),
        "target_meta": target_meta if args.save_neighbor_meta else None,
        "synth_meta": synth_meta if args.save_neighbor_meta else None,
    }
    if args.use_margin and margin is not None and margin_meta is not None:
        raw["margins"] = margin.tolist()
        raw["margin_meta"] = margin_meta if args.save_neighbor_meta else None

    raw_path = os.path.join(args.outdir, f"scores_step{step}.json")
    with open(raw_path, "w") as f:
        json.dump(raw, f)
    print(f"[Saved] raw scores -> {raw_path}")

    # Save row summary
    row = {
        "step": int(step),
        "ckpt": ckpt,
        "n_valid": int(len(kept_bugs)),
        "target_cos": tstats,
        "synthetic_cos": sstats,
        "use_margin": bool(args.use_margin),
    }
    if mstats is not None:
        row["margin"] = mstats

    row_path = os.path.join(args.outdir, f"row_step{step}.json")
    with open(row_path, "w") as f:
        json.dump(row, f, indent=2)
    print(f"[Saved] row summary -> {row_path}")

    # Human-readable stats
    print(f"[Stats] target cosine mean={tstats['mean']:.4f}, synthetic cosine mean={sstats['mean']:.4f}")
    if mstats is not None:
        print(f"[Stats] margin mean={mstats['mean']:.4f}  (target - synthetic)")

    # Optional: print a few neighbor IDs to sanity check
    if args.print_neighbors > 0:
        k = int(args.print_neighbors)
        print(f"\n[Neighbors] Showing top-k neighbor task_ids for first {min(5, len(target_meta))} examples (k={k})")
        for i in range(min(5, len(target_meta))):
            tm = target_meta[i]
            sm = synth_meta[i]
            print(f"  ex{i}: target_cos={tm.get('avg_cosine_target', None):.3f}  synth_cos={sm.get('avg_cosine_target', None):.3f}")
            t_ids = tm.get("target_top_k_task_ids", [])[:k]
            s_ids = sm.get("target_top_k_task_ids", [])[:k]
            print(f"     target NN ids: {t_ids}")
            print(f"     synth  NN ids: {s_ids}")
            if args.use_margin and margin_meta is not None:
                mm = margin_meta[i]
                print(f"     margin={mm.get('margin', None):.3f}  neg_cos={mm.get('avg_cosine_negative', None):.3f}")

    return row


# -------------------------
# Multi-ckpt driver (subprocess isolation)
# -------------------------

def list_ckpts_from_glob(ckpt_glob: str) -> List[str]:
    ckpts = sorted(glob.glob(ckpt_glob))
    if not ckpts:
        raise ValueError(f"No checkpoints matched: {ckpt_glob}")
    ckpts = sorted(ckpts, key=lambda p: extract_step(p))
    return ckpts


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
            sys.executable, "-m", "examples.bugs_refactor.analyze_selfplay_drift",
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
            "--embed_model_name", args.embed_model_name,
            "--embed_mode", args.embed_mode,
            "--diff_context_lines", str(args.diff_context_lines),
            "--top_k", str(args.top_k),
            "--target_pool_datasets", args.target_pool_datasets,
            "--synthetic_pool_datasets", args.synthetic_pool_datasets,
            "--target_pool_path", args.target_pool_path or "",
            "--synthetic_pool_path", args.synthetic_pool_path or "",
            "--ci", args.ci,
            "--qlo", str(args.qlo),
            "--qhi", str(args.qhi),
            "--margin_temperature", str(args.margin_temperature),
            "--print_neighbors", str(args.print_neighbors),
            "--max_print_chars", str(args.max_print_chars),
            "--print_generated_k", str(args.print_generated_k),
            "--print_pool_k", str(args.print_pool_k),
            "--print_example_bugs_k", str(args.print_example_bugs_k),
            "--save_generated_examples_json", str(args.save_generated_examples_json),
        ]

        if args.embed_include_problem:
            cmd.append("--embed_include_problem")
        if args.save_pools_to_outdir:
            cmd.append("--save_pools_to_outdir")
        if args.filter_valid_bugs:
            cmd.append("--filter_valid_bugs")
        if args.diff_edits_only:
            cmd.append("--diff_edits_only")
        if args.use_margin:
            cmd.append("--use_margin")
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

    targ_mean = [float(r["target_cos"]["mean"]) for r in results]
    targ_lo = [float(r["target_cos"]["err_lo"]) for r in results]
    targ_hi = [float(r["target_cos"]["err_hi"]) for r in results]

    syn_mean = [float(r["synthetic_cos"]["mean"]) for r in results]
    syn_lo = [float(r["synthetic_cos"]["err_lo"]) for r in results]
    syn_hi = [float(r["synthetic_cos"]["err_hi"]) for r in results]

    plt.figure()
    plt.errorbar(steps, targ_mean, yerr=[targ_lo, targ_hi], marker="o", linestyle="-", label="avg cosine to TARGET pool")
    plt.errorbar(steps, syn_mean, yerr=[syn_lo, syn_hi], marker="s", linestyle="-", label="avg cosine to SYNTHETIC pool")
    plt.xlabel("training step")
    plt.ylabel("avg cosine similarity")
    plt.title("Self-play drift: cosine similarity to target vs synthetic pools")
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "drift_cosine.png")
    plt.savefig(fig_path, dpi=200)
    print(f"[Saved] plot -> {fig_path}")

    if any(r.get("use_margin", False) and ("margin" in r) for r in results):
        m_mean = [float(r["margin"]["mean"]) if "margin" in r else np.nan for r in results]
        m_lo = [float(r["margin"]["err_lo"]) if "margin" in r else 0.0 for r in results]
        m_hi = [float(r["margin"]["err_hi"]) if "margin" in r else 0.0 for r in results]

        plt.figure()
        plt.errorbar(steps, m_mean, yerr=[m_lo, m_hi], marker="^", linestyle="-", label="margin = target_cos - synth_cos")
        plt.xlabel("training step")
        plt.ylabel("cosine margin")
        plt.title("Self-play drift: margin (target - synthetic)")
        plt.legend()
        plt.tight_layout()
        mfig_path = os.path.join(args.outdir, "drift_margin.png")
        plt.savefig(mfig_path, dpi=200)
        print(f"[Saved] plot -> {mfig_path}")


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    # Multi-ckpt mode
    ap.add_argument("--ckpt_glob", type=str, default="", help="Glob for checkpoint dirs (e.g., .../global_step_*/actor_merged)")
    ap.add_argument("--single_ckpt", type=str, default="", help="Run exactly one checkpoint (used by subprocess driver)")

    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--base_tokenizer", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor_parallel_size")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)

    # Generation
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=512)

    # Eval tasks (the tasks you generate bugs on)
    ap.add_argument("--eval_dataset", type=str, default="bigcodebench")
    ap.add_argument("--eval_split", type=str, default="train")
    ap.add_argument("--n_eval_tasks", type=int, default=128)
    ap.add_argument("--eval_seed", type=int, default=123)

    # Optional: example bugs for generator prompt (few-shot)
    ap.add_argument("--example_bugs_datasets", type=str, default="", help='e.g. "bugbench_human:train"')
    ap.add_argument("--n_example_bugs", type=int, default=0)

    # Validity filter
    ap.add_argument("--filter_valid_bugs", action="store_true", help="If set, keep only bugs that compile+fail tests")

    # Similarity embedder / pools
    ap.add_argument("--embed_model_name", type=str, default="voyage-code-3")
    ap.add_argument("--embed_mode", type=str, default="diff", choices=["diff", "buggy"])
    ap.add_argument("--embed_include_problem", action="store_true")
    ap.add_argument("--top_k", type=int, default=5)

    ap.add_argument("--diff_context_lines", type=int, default=3, help="Unified diff context lines (used when embed_mode=diff)")
    ap.add_argument("--diff_edits_only", action="store_true", help="If set, embed only +/- edit lines of the diff (drops headers/hunks/context)")

    ap.add_argument("--target_pool_datasets", type=str, required=True,
                    help='e.g. "bugbench_human:test_small,bugbench_qwen7b_sampled:test_small"')
    ap.add_argument("--synthetic_pool_datasets", type=str, required=True,
                    help='e.g. "bugbench_base:test_small" (or your self-play synthetic dataset)')

    ap.add_argument("--target_pool_path", type=str, default="", help="Optional ReferencePool.load() prefix")
    ap.add_argument("--synthetic_pool_path", type=str, default="", help="Optional ReferencePool.load() prefix")
    ap.add_argument("--save_pools_to_outdir", action="store_true", help="If building pools, save them into outdir")

    # Margin (relative drift)
    ap.add_argument("--use_margin", action="store_true", help="If set, compute margin = target_cos - synthetic_cos using negative_pool")
    ap.add_argument("--margin_temperature", type=float, default=5.0, help="Only affects normalized score; we still log raw margin")

    # Plot controls
    ap.add_argument("--ci", type=str, default="sem", choices=["none", "sem", "quantile"])
    ap.add_argument("--qlo", type=float, default=0.1)
    ap.add_argument("--qhi", type=float, default=0.9)

    # Debug / sanity
    ap.add_argument("--print_neighbors", type=int, default=0, help="Print top-k neighbor task_ids for a few examples")
    ap.add_argument("--save_neighbor_meta", action="store_true", help="Save per-example meta (including neighbor ids/sims) into scores_step*.json")

    # NEW: printing / inspection knobs
    ap.add_argument("--max_print_chars", type=int, default=2000, help="Max chars to print per block (problem/code/embedding_text).")
    ap.add_argument("--print_generated_k", type=int, default=0, help="Print the first K generated bugs (problem/correct/buggy + embedding text).")
    ap.add_argument("--print_raw_generation", action="store_true", help="Also print raw model output before code-fence stripping.")
    ap.add_argument("--print_pool_k", type=int, default=0, help="Print K example items from each pool (target + synthetic).")
    ap.add_argument("--print_example_bugs_k", type=int, default=0, help="Print K example bugs used for prompt conditioning.")
    ap.add_argument("--save_generated_examples_json", type=int, default=0, help="Save first K generated examples to JSON in outdir (0 disables).")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # If we are in single-ckpt mode, run it here.
    if args.single_ckpt:
        run_single_ckpt(args)
        return

    # Otherwise, multi-ckpt driver requires --ckpt_glob.
    if not args.ckpt_glob:
        raise ValueError("Provide either --single_ckpt or --ckpt_glob")

    run_all_ckpts_via_subprocess(args)


if __name__ == "__main__":
    main()

