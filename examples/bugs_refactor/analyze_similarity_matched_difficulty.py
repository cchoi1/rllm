#!/usr/bin/env python3
"""
examples/bugs_refactor/analyze_similarity_matched_difficulty.py

Similarity-matched, step-contrasted “difficulty curves” for self-play generators.

What it does (high level):
- For each generator checkpoint (step):
  (1) GEN stage: generate one bug per eval task -> bugs_step{step}.jsonl
  (2) FIX stage: compute similarity-to-pools for each bug AND evaluate a *fixed* fixer checkpoint
      with *multiple attempts* (pass@K) -> per_example_step{step}.jsonl + summary_step{step}.json
- Aggregate: for each pool, bucket bugs by similarity quantiles and plot fixer pass@K rate
  as a function of (generator step, similarity bucket).

Key features:
- Safe on 2 GPUs via subprocess stages pinned with CUDA_VISIBLE_DEVICES.
- Multi-pool similarity: --target_pools "bugbench_human:test_small bigcodebench_human:test_small ..."
- Fixer supports multiple attempts: --fix_n_attempts K (default 4). fix_pass = any(pass over K).

Outputs:
- bugs_step{step}.jsonl
- per_example_step{step}.jsonl: gen_step, task_id, fix_pass, bug_valid, sim_<pooltag>, (optional) fix_pass_k, n_fix_attempts
- summary_step{step}.json: step-level pass@K and sim stats
- plots/tables per pool:
    heatmap_passrate_by_sim_quantile__<pooltag>.png
    lines_passrate_by_sim_quantile__<pooltag>.png
    sim_quantile_passrate_table__<pooltag>.json
- multi_pool_outputs_manifest.json

Example:
python -m examples.bugs_refactor.analyze_similarity_matched_difficulty \
  --gen_ckpt_glob "$HOME/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe-merged/global_step_*/actor_merged" \
  --fixer_ckpt "$HOME/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe-merged/global_step_90/actor_merged" \
  --base_tokenizer "Qwen/Qwen2.5-Coder-7B-Instruct" \
  --eval_dataset bigcodebench --eval_split test_small --n_eval_tasks 128 --eval_seed 123 \
  --target_pools "bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small" \
  --embed_model_name voyage-code-3 --embed_mode diff --include_failed_test_output \
  --knn_k 20 --n_quantiles 5 \
  --fix_n_attempts 4 \
  --outdir ./sim_matched_difficulty \
  --gen_gpu 0 --fix_gpu 1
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

from examples.bugs.prompts import (
    _build_bug_generator_prompt,
    _build_bug_fixer_prompt,
    _extract_failed_test_output,
)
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


def extract_code(text: str) -> str:
    """
    More robust code extraction for fixer outputs:
    - Prefer fenced code blocks
    - Else try to start from first 'def ' or 'class '
    - Else return stripped text
    """
    t = (text or "").strip()

    blocks = re.findall(r"```(?:python)?\s*(.*?)\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max((b.strip() for b in blocks), key=len)

    m2 = re.search(r"(?s)(\n|^)(def |class )", t)
    if m2:
        return t[m2.start(2):].strip()

    return t


def _task_uid(task: Dict[str, Any], fallback: str = "") -> str:
    return str(task.get("task_id") or task.get("uid") or task.get("index") or fallback)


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
    """Monkeypatch unified diff builder so embed_mode=diff only includes +/- lines."""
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


def build_fixer_messages(
    *,
    task: Dict[str, Any],
    buggy_code: str,
    failed_test_output: str,
    fixer_system_prompt: Optional[str],
    include_failed: bool,
) -> List[Dict[str, str]]:
    problem = (_get_problem(task) or "").strip()
    prompt = _build_bug_fixer_prompt(
        problem,
        buggy_code,
        include_failed_test_output=bool(include_failed),
        failed_test_output=(failed_test_output or ""),
    )
    messages: List[Dict[str, str]] = []
    if fixer_system_prompt:
        messages.append({"role": "system", "content": fixer_system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _sanitize_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s.strip())


def parse_dataset_spec(spec: str) -> Tuple[str, str]:
    s = (spec or "").strip()
    if ":" not in s:
        return s, "train"
    ds, sp = s.split(":", 1)
    return ds.strip(), sp.strip()


def parse_target_pools(space_separated: str) -> List[Tuple[str, str]]:
    """
    Returns list of (tag, spec).
    Tag defaults to dataset name portion before ':' (sanitized).
    Ensures uniqueness by suffixing __{i} if needed.
    """
    toks = [t for t in (space_separated or "").split() if t.strip()]
    if not toks:
        raise ValueError("Empty --target_pools. Provide space-separated dataset specs like 'bugbench_human:test_small ...'")
    out: List[Tuple[str, str]] = []
    seen: Dict[str, int] = {}
    for i, spec in enumerate(toks):
        ds, _ = parse_dataset_spec(spec)
        tag = _sanitize_tag(ds) or f"pool{i}"
        if tag in seen:
            seen[tag] += 1
            tag = f"{tag}__{seen[tag]}"
        else:
            seen[tag] = 0
        out.append((tag, spec))
    return out


def _summary_path(outdir: str, gen_step: int) -> str:
    return os.path.join(outdir, f"summary_step{gen_step}.json")


def _format_step_summary_line(summary: Dict[str, Any]) -> str:
    sim_means = sorted([(k, v) for k, v in summary.items() if k.startswith("sim_") and k.endswith("_mean")])
    parts = [
        f"step={summary.get('gen_step')}",
        f"n={summary.get('n_kept')}",
        f"pass_rate={summary.get('fix_pass_rate', float('nan')):.3f}",
        f"pass@{summary.get('fix_n_attempts', '?')}={summary.get('fix_pass_rate', float('nan')):.3f}",
    ]
    for k, v in sim_means:
        parts.append(f"{k}={float(v):.4f}")
    return "[Step Summary] " + " ".join(parts)


# -------------------------
# Pool (embeddings) + KNN sim
# -------------------------

def load_tasks(ds_name: str, split: str) -> List[Dict[str, Any]]:
    ds = DatasetRegistry.load_dataset(ds_name, split)
    if ds is None:
        raise ValueError(f"Dataset not found: {ds_name}:{split}")
    return [dict(t) if isinstance(t, dict) else t for t in list(ds.get_data())]


def _pool_cache_paths(outdir: str, pool_tag: str) -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)
    safe = _sanitize_tag(pool_tag)
    emb_path = os.path.join(outdir, f"pool_{safe}_embs.npy")
    meta_path = os.path.join(outdir, f"pool_{safe}_meta.json")
    return emb_path, meta_path


def build_or_load_pool(
    *,
    outdir: str,
    pool_spec: str,
    pool_tag: str,
    embedder: CodeEmbedder,
) -> Tuple[np.ndarray, List[str]]:
    """
    Returns:
      pool_embs: (N, D) float32 L2-normalized
      pool_task_ids: length N
    Cached per pool_tag.
    """
    emb_path, meta_path = _pool_cache_paths(outdir, pool_tag)

    if os.path.exists(emb_path) and os.path.exists(meta_path):
        pool_embs = np.load(emb_path).astype(np.float32)
        with open(meta_path) as f:
            meta = json.load(f)
        pool_task_ids = [m["task_id"] for m in meta]
        print(f"[Pool:{pool_tag}] Loaded cached: N={pool_embs.shape[0]} from {emb_path}")
        return pool_embs, pool_task_ids

    ds_name, split = parse_dataset_spec(pool_spec)
    tasks = load_tasks(ds_name, split)

    texts: List[str] = []
    task_ids: List[str] = []
    for i, t in enumerate(tasks):
        problem = (_get_problem(t) or "").strip()
        buggy = (t.get("buggy_solution") or t.get("buggy") or t.get("buggy_code") or "").strip()
        if not buggy:
            continue
        correct = (_get_reference_solution(t) or "").strip() or None
        texts.append(
            build_embedding_text_for_bug(
                problem=problem,
                buggy_code=buggy,
                correct_code=correct,
                cfg=embedder.config,
            )
        )
        task_ids.append(_task_uid(t, fallback=str(i)))

    if not texts:
        raise RuntimeError(f"Pool {pool_tag} ({pool_spec}): no buggy solutions found.")

    print(f"[Pool:{pool_tag}] Embedding {len(texts)} items from {pool_spec}")
    embs = embedder.embed(texts, input_type="document").astype(np.float32)
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)

    np.save(emb_path, embs)
    with open(meta_path, "w") as f:
        json.dump([{"task_id": tid} for tid in task_ids], f, indent=2)

    print(f"[Pool:{pool_tag}] Saved cache -> {emb_path}")
    return embs, task_ids


def knn_mean_topk_cosine(
    *,
    q_embs: np.ndarray,           # (B, D) L2-normalized
    q_task_ids: List[str],        # length B
    pool_embs: np.ndarray,        # (N, D) L2-normalized
    pool_task_ids: List[str],     # length N
    k: int,
    exclude_same_task: bool = True,
) -> np.ndarray:
    """Return per-query mean(top-k cosine), with optional same-task exclusion."""
    assert q_embs.ndim == 2 and pool_embs.ndim == 2
    B, _ = q_embs.shape
    sims = q_embs @ pool_embs.T  # (B, N)
    out = np.zeros(B, dtype=np.float32)

    N = pool_embs.shape[0]
    k = max(1, min(int(k), N))

    for i in range(B):
        row = sims[i]
        cand = min(N, max(k * 10, k + 50))
        idx_part = np.argpartition(-row, cand - 1)[:cand]
        idx_sorted = idx_part[np.argsort(-row[idx_part])]

        chosen: List[int] = []
        qtid = q_task_ids[i]
        for j in idx_sorted:
            if exclude_same_task and pool_task_ids[j] == qtid:
                continue
            chosen.append(int(j))
            if len(chosen) >= k:
                break
        if not chosen:
            chosen = [int(j) for j in idx_sorted[:k]]

        out[i] = float(np.mean(row[chosen]))
    return out


# -------------------------
# Two-stage single-ckpt logic
# -------------------------

def _bugs_path(outdir: str, gen_step: int) -> str:
    return os.path.join(outdir, f"bugs_step{gen_step}.jsonl")


def _per_example_path(outdir: str, gen_step: int) -> str:
    return os.path.join(outdir, f"per_example_step{gen_step}.jsonl")


def gen_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs ONLY the generator on this process's visible GPU(s). Writes bugs_step{step}.jsonl."""
    os.makedirs(args.outdir, exist_ok=True)
    maybe_monkeypatch_edit_only_diff(bool(args.diff_edits_only))

    eval_ds = DatasetRegistry.load_dataset(args.eval_dataset, args.eval_split)
    if eval_ds is None:
        raise ValueError(f"Eval dataset not found: {args.eval_dataset}:{args.eval_split}")
    all_eval = list(eval_ds.get_data())

    rng = random.Random(args.eval_seed)
    idx = list(range(len(all_eval)))
    rng.shuffle(idx)
    eval_tasks = [all_eval[i] for i in idx[: args.n_eval_tasks]]
    print(f"[Eval] {args.eval_dataset}:{args.eval_split} -> {len(eval_tasks)} tasks (seed={args.eval_seed})")

    tok = AutoTokenizer.from_pretrained(args.base_tokenizer, trust_remote_code=True)

    gen_step = extract_step(args.gen_single_ckpt)
    print(f"\n=== [GEN ONLY] step={gen_step} path={args.gen_single_ckpt} ===")
    gen_llm = LLM(
        model=args.gen_single_ckpt,
        tokenizer=args.base_tokenizer,
        tensor_parallel_size=int(args.gen_tp),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_mem_util),
        trust_remote_code=True,
    )

    gen_sp = SamplingParams(
        temperature=float(args.gen_temperature),
        top_p=float(args.gen_top_p),
        max_tokens=int(args.gen_max_new_tokens),
        n=1,
    )

    gen_prompts: List[str] = []
    meta_rows: List[Dict[str, Any]] = []
    for t in eval_tasks:
        problem = _get_problem(t) or ""
        correct_code = _get_reference_solution(t)
        if not correct_code:
            raise KeyError("Eval task missing reference_solution/canonical_solution required for bug generation.")
        prompt = _build_bug_generator_prompt(problem, correct_code)
        messages: List[Dict[str, str]] = []
        if args.gen_system_prompt:
            messages.append({"role": "system", "content": args.gen_system_prompt})
        messages.append({"role": "user", "content": prompt})
        gen_prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        meta_rows.append({"task_id": _task_uid(t, fallback=""), "task": dict(t) if isinstance(t, dict) else t})

    gen_outs = gen_llm.generate(gen_prompts, gen_sp)
    buggy_codes = [strip_code_fences(o.outputs[0].text if o.outputs else "") for o in gen_outs]

    out_fn = _bugs_path(args.outdir, gen_step)
    kept = 0
    with open(out_fn, "w") as f:
        for row, bug in zip(meta_rows, buggy_codes):
            t = row["task"]
            task_info = normalize_task_info(t)
            fail_out = ""
            is_valid = True

            if args.filter_valid_bugs or args.include_failed_test_output:
                try:
                    ro = code_reward_fn(task_info=task_info, action=bug)
                except Exception as e:
                    ro = type("Tmp", (), {"metadata": {"error": str(e)}, "is_correct": False})()
                meta = getattr(ro, "metadata", {}) or {}
                if args.include_failed_test_output:
                    try:
                        fail_out = _extract_failed_test_output(meta) or ""
                    except Exception:
                        fail_out = ""
                if args.filter_valid_bugs:
                    bug_valid, _ = check_bug_validity(
                        bug_meta=meta,
                        bug_reward_output=ro,
                        compile_errors_invalid=True,
                    )
                    is_valid = bool(bug_valid)

            if (not args.filter_valid_bugs) or is_valid:
                kept += 1
                f.write(
                    json.dumps(
                        {
                            "gen_step": int(gen_step),
                            "task_id": row["task_id"],
                            "buggy_code": bug,
                            "failed_test_output": fail_out,
                            "bug_valid": bool(is_valid),
                            "task": row["task"],
                        }
                    )
                    + "\n"
                )

    print(f"[GEN] wrote {kept}/{len(buggy_codes)} bugs -> {out_fn}")
    return {"gen_step": int(gen_step), "n_kept": int(kept), "bugs_path": out_fn}


def fix_only(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs ONLY the fixer on this process's visible GPU(s). Reads bugs_*.jsonl, writes per_example_*.jsonl."""
    os.makedirs(args.outdir, exist_ok=True)
    maybe_monkeypatch_edit_only_diff(bool(args.diff_edits_only))

    gen_step = extract_step(args.gen_single_ckpt)
    bugs_fn = _bugs_path(args.outdir, gen_step)
    if not os.path.exists(bugs_fn):
        raise FileNotFoundError(f"Missing bugs file for step {gen_step}: {bugs_fn}")

    # parse target pools
    target_pools = parse_target_pools(args.target_pools)

    # embedder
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

    # load/build each pool
    pools: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    for tag, spec in target_pools:
        pools[tag] = build_or_load_pool(outdir=args.outdir, pool_spec=spec, pool_tag=tag, embedder=embedder)

    tok = AutoTokenizer.from_pretrained(args.base_tokenizer, trust_remote_code=True)

    print(f"\n=== [FIX ONLY] step={gen_step} fixer={args.fixer_ckpt} ===")
    print("[Pools] computing similarities for:", ", ".join([t for t, _ in target_pools]))
    print(f"[Fix] using pass@{int(args.fix_n_attempts)} (n attempts per bug)")

    fix_llm = LLM(
        model=args.fixer_ckpt,
        tokenizer=args.base_tokenizer,
        tensor_parallel_size=int(args.fix_tp),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_mem_util),
        trust_remote_code=True,
    )
    fix_sp = SamplingParams(
        temperature=float(args.fix_temperature),
        top_p=float(args.fix_top_p),
        max_tokens=int(args.fix_max_new_tokens),
        n=int(args.fix_n_attempts),
    )

    # load bugs
    kept_tasks: List[Dict[str, Any]] = []
    kept_bugs: List[str] = []
    kept_failouts: List[str] = []
    kept_task_ids: List[str] = []
    kept_bug_valid: List[bool] = []

    with open(bugs_fn) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            kept_tasks.append(r["task"])
            kept_bugs.append(r["buggy_code"])
            kept_failouts.append(r.get("failed_test_output", "") or "")
            kept_task_ids.append(str(r.get("task_id", "")))
            kept_bug_valid.append(bool(r.get("bug_valid", True)))

    if not kept_bugs:
        out_path = _per_example_path(args.outdir, gen_step)
        open(out_path, "w").close()
        print(f"[FIX] no bugs found -> wrote empty {out_path}")
        return {"gen_step": int(gen_step), "n_kept": 0, "error": "no_kept_bugs"}

    # embed generated bugs once
    texts: List[str] = []
    for t, bug in zip(kept_tasks, kept_bugs):
        problem = (_get_problem(t) or "").strip()
        correct = (_get_reference_solution(t) or "").strip() or None
        texts.append(
            build_embedding_text_for_bug(
                problem=problem,
                buggy_code=bug,
                correct_code=correct,
                cfg=embedder.config,
            )
        )
    q_embs = embedder.embed(texts, input_type="document").astype(np.float32)
    q_embs = q_embs / (np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-12)

    # compute sims for each pool
    sims_by_tag: Dict[str, np.ndarray] = {}
    for tag, _spec in target_pools:
        pool_embs, pool_task_ids = pools[tag]
        sims_by_tag[tag] = knn_mean_topk_cosine(
            q_embs=q_embs,
            q_task_ids=kept_task_ids,
            pool_embs=pool_embs,
            pool_task_ids=pool_task_ids,
            k=int(args.knn_k),
            exclude_same_task=bool(args.exclude_same_task),
        )

    # ask fixer
    fix_prompts: List[str] = []
    for t, bug, fo in zip(kept_tasks, kept_bugs, kept_failouts):
        msgs = build_fixer_messages(
            task=t,
            buggy_code=bug,
            failed_test_output=fo,
            fixer_system_prompt=args.fix_system_prompt,
            include_failed=bool(args.include_failed_test_output),
        )
        fix_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    fix_outs = fix_llm.generate(fix_prompts, fix_sp)

    # Evaluate pass@K: any attempt passes
    passes_any: List[bool] = []
    passes_k: List[int] = []  # number of passing attempts among K

    for t, out in zip(kept_tasks, fix_outs):
        task_info = normalize_task_info(t)
        ok_list: List[bool] = []

        outs = getattr(out, "outputs", None) or []
        # outs length should be K, but be defensive
        for o in outs:
            cand = o.text or ""
            try:
                ro = code_reward_fn(task_info=task_info, action=cand)
                ok = bool(getattr(ro, "is_correct", False))
            except Exception:
                ok = False
            ok_list.append(ok)

        k_pass = int(sum(1 for x in ok_list if x))
        passes_k.append(k_pass)
        passes_any.append(k_pass > 0)

    # write per-example (include all sim_<tag>)
    out_path = _per_example_path(args.outdir, gen_step)
    with open(out_path, "w") as f:
        for i in range(len(kept_tasks)):
            row: Dict[str, Any] = {
                "gen_step": int(gen_step),
                "task_id": kept_task_ids[i],
                "fix_pass": bool(passes_any[i]),              # pass@K (any)
                "fix_pass_k": int(passes_k[i]),              # how many attempts passed (0..K)
                "n_fix_attempts": int(args.fix_n_attempts),
                "bug_valid": bool(kept_bug_valid[i]),
            }
            for tag in sims_by_tag:
                row[f"sim_{tag}"] = float(sims_by_tag[tag][i])
            f.write(json.dumps(row) + "\n")
    print(f"[Saved] per-example -> {out_path}")

    summary: Dict[str, Any] = {
        "gen_step": int(gen_step),
        "n_kept": int(len(kept_tasks)),
        "fix_n_attempts": int(args.fix_n_attempts),
        "fix_pass_rate": float(np.mean(passes_any)) if len(passes_any) else 0.0,  # pass@K rate
        "fix_pass_k_mean": float(np.mean(passes_k)) if len(passes_k) else 0.0,
    }
    for tag in sims_by_tag:
        summary[f"sim_{tag}_mean"] = float(np.mean(sims_by_tag[tag])) if len(sims_by_tag[tag]) else float("nan")
        summary[f"sim_{tag}_std"] = float(np.std(sims_by_tag[tag])) if len(sims_by_tag[tag]) else float("nan")

    summ_path = _summary_path(args.outdir, gen_step)
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] summary -> {summ_path}", flush=True)
    print(_format_step_summary_line(summary), flush=True)

    return summary


# -------------------------
# Aggregation + plotting (per pool)
# -------------------------

def list_ckpts_from_glob(ckpt_glob: str) -> List[str]:
    ckpts = sorted(glob.glob(ckpt_glob))
    if not ckpts:
        raise ValueError(f"No checkpoints matched: {ckpt_glob}")
    return sorted(ckpts, key=extract_step)


def _collect_rows(outdir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fn in sorted(glob.glob(os.path.join(outdir, "per_example_step*.jsonl")), key=extract_step):
        with open(fn) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    return rows


def aggregate_and_plot(args: argparse.Namespace) -> None:
    rows = _collect_rows(args.outdir)
    if not rows:
        print("[Warn] No per-example files found; nothing to aggregate.")
        return

    steps = sorted({int(r["gen_step"]) for r in rows})
    passes = np.array([1.0 if bool(r["fix_pass"]) else 0.0 for r in rows], dtype=np.float32)  # pass@K
    step_arr = np.array([int(r["gen_step"]) for r in rows], dtype=np.int32)

    sim_keys = sorted({k for r in rows for k in r.keys() if k.startswith("sim_")})
    if not sim_keys:
        print("[Warn] No sim_* columns found in per-example rows; nothing to plot.")
        return

    q = max(2, int(args.n_quantiles))
    all_tables: Dict[str, Any] = {"n_quantiles": q, "pools": {}}

    for sim_key in sim_keys:
        pooltag = sim_key[len("sim_"):]
        sims = np.array([float(r.get(sim_key, np.nan)) for r in rows], dtype=np.float32)

        if np.isnan(sims).all():
            print(f"[Warn] {sim_key} is all-NaN; skipping.")
            continue

        edges = np.quantile(sims, q=np.linspace(0.0, 1.0, q + 1))
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-6

        bucket = np.clip(np.digitize(sims, edges[1:-1], right=False), 0, q - 1)

        step_to_idx = {s: i for i, s in enumerate(sorted(steps))}
        mat = np.full((len(steps), q), np.nan, dtype=np.float32)
        counts = np.zeros((len(steps), q), dtype=np.int32)

        for s in steps:
            si = step_to_idx[s]
            for b in range(q):
                mask = (step_arr == s) & (bucket == b)
                n = int(mask.sum())
                counts[si, b] = n
                if n > 0:
                    mat[si, b] = float(passes[mask].mean())

        table = []
        for i, s in enumerate(sorted(steps)):
            row = {"gen_step": int(s), "n_total": int((step_arr == s).sum())}
            for b in range(q):
                row[f"bucket_{b}_pass_rate"] = None if np.isnan(mat[i, b]) else float(mat[i, b])
                row[f"bucket_{b}_count"] = int(counts[i, b])
            table.append(row)

        table_path = os.path.join(args.outdir, f"sim_quantile_passrate_table__{_sanitize_tag(pooltag)}.json")
        with open(table_path, "w") as f:
            json.dump(
                {
                    "pool": pooltag,
                    "sim_key": sim_key,
                    "n_quantiles": q,
                    "quantile_edges": [float(x) for x in edges.tolist()],
                    "rows": table,
                    "fix_n_attempts": int(args.fix_n_attempts),
                    "metric": "pass@K",
                },
                f,
                indent=2,
            )
        print(f"[Saved] table -> {table_path}")

        # heatmap
        plt.figure(figsize=(10, 5))
        show = np.ma.masked_invalid(mat)
        plt.imshow(show, aspect="auto", origin="lower")
        plt.colorbar(label=f"fixer pass@{int(args.fix_n_attempts)} rate")
        plt.yticks(ticks=np.arange(len(steps)), labels=[str(s) for s in sorted(steps)])
        plt.xticks(ticks=np.arange(q), labels=[f"Q{b+1}" for b in range(q)])
        plt.xlabel(f"{sim_key} quantile bucket (global)")
        plt.ylabel("generator step")
        plt.title(f"Similarity-matched difficulty: pass@{int(args.fix_n_attempts)} by {sim_key} quantile")
        plt.tight_layout()
        heat_path = os.path.join(args.outdir, f"heatmap_passrate_by_sim_quantile__{_sanitize_tag(pooltag)}.png")
        plt.savefig(heat_path, dpi=200)
        print(f"[Saved] plot -> {heat_path}")

        # lines
        plt.figure(figsize=(10, 5))
        xs = np.arange(q)
        for i, s in enumerate(sorted(steps)):
            plt.plot(xs, mat[i], marker="o", label=f"step {s}")
        plt.xticks(xs, [f"Q{b+1}" for b in range(q)])
        plt.xlabel(f"{sim_key} quantile bucket (global)")
        plt.ylabel(f"fixer pass@{int(args.fix_n_attempts)} rate")
        plt.title(f"Difficulty curves: pass@{int(args.fix_n_attempts)} within {sim_key} buckets")
        plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        plt.tight_layout()
        line_path = os.path.join(args.outdir, f"lines_passrate_by_sim_quantile__{_sanitize_tag(pooltag)}.png")
        plt.savefig(line_path, dpi=200)
        print(f"[Saved] plot -> {line_path}")

        all_tables["pools"][pooltag] = {
            "sim_key": sim_key,
            "table_path": table_path,
            "heatmap_path": heat_path,
            "lines_path": line_path,
        }

    manifest_path = os.path.join(args.outdir, "multi_pool_outputs_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(all_tables, f, indent=2)
    print(f"[Saved] manifest -> {manifest_path}")


# -------------------------
# Driver: 2-stage subprocess per ckpt, pinned to GPUs
# -------------------------

def run_all_ckpts_via_subprocess(args: argparse.Namespace) -> None:
    os.makedirs(args.outdir, exist_ok=True)

    ckpts = list_ckpts_from_glob(args.gen_ckpt_glob)
    print(f"[CKPTS] Matched {len(ckpts)} generator checkpoints")
    for c in ckpts[: min(12, len(ckpts))]:
        print(f"  - {c}")
    if len(ckpts) > 12:
        print("  ...")

    for ckpt in ckpts:
        step = extract_step(ckpt)

        # --- stage 1: generator on gen_gpu
        gen_cmd = [
            sys.executable, "-m", "examples.bugs_refactor.analyze_similarity_matched_difficulty",
            "--mode", "gen_only",
            "--gen_single_ckpt", ckpt,
            "--fixer_ckpt", args.fixer_ckpt,  # unused in gen_only
            "--outdir", args.outdir,
            "--base_tokenizer", args.base_tokenizer,
            "--eval_dataset", args.eval_dataset,
            "--eval_split", args.eval_split,
            "--n_eval_tasks", str(args.n_eval_tasks),
            "--eval_seed", str(args.eval_seed),
            "--target_pools", args.target_pools,  # unused in gen_only but keep uniform
            "--max_model_len", str(args.max_model_len),
            "--gpu_mem_util", str(args.gpu_mem_util),
            "--gen_tp", str(args.gen_tp),
            "--gen_temperature", str(args.gen_temperature),
            "--gen_top_p", str(args.gen_top_p),
            "--gen_max_new_tokens", str(args.gen_max_new_tokens),
        ]
        if args.diff_edits_only:
            gen_cmd.append("--diff_edits_only")
        if args.filter_valid_bugs:
            gen_cmd.append("--filter_valid_bugs")
        if args.include_failed_test_output:
            gen_cmd.append("--include_failed_test_output")
        if args.gen_system_prompt:
            gen_cmd += ["--gen_system_prompt", args.gen_system_prompt]

        gen_env = os.environ.copy()
        gen_env["CUDA_VISIBLE_DEVICES"] = str(args.gen_gpu)

        print(f"\n[Stage GEN] step={step} CUDA_VISIBLE_DEVICES={gen_env['CUDA_VISIBLE_DEVICES']}\n  {' '.join(gen_cmd)}")
        t0 = time.time()
        r = subprocess.run(gen_cmd, env=gen_env)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"[Warn] GEN failed for step={step} (rc={r.returncode}) after {dt:.1f}s; skipping step.")
            continue

        # --- stage 2: fixer on fix_gpu
        fix_cmd = [
            sys.executable, "-m", "examples.bugs_refactor.analyze_similarity_matched_difficulty",
            "--mode", "fix_only",
            "--gen_single_ckpt", ckpt,
            "--fixer_ckpt", args.fixer_ckpt,
            "--outdir", args.outdir,
            "--base_tokenizer", args.base_tokenizer,
            "--target_pools", args.target_pools,
            "--embed_model_name", args.embed_model_name,
            "--embed_mode", args.embed_mode,
            "--diff_context_lines", str(args.diff_context_lines),
            "--knn_k", str(args.knn_k),
            "--max_model_len", str(args.max_model_len),
            "--gpu_mem_util", str(args.gpu_mem_util),
            "--fix_tp", str(args.fix_tp),
            "--fix_temperature", str(args.fix_temperature),
            "--fix_top_p", str(args.fix_top_p),
            "--fix_max_new_tokens", str(args.fix_max_new_tokens),
            "--fix_n_attempts", str(args.fix_n_attempts),
        ]
        if args.embed_include_problem:
            fix_cmd.append("--embed_include_problem")
        if args.diff_edits_only:
            fix_cmd.append("--diff_edits_only")
        if args.exclude_same_task:
            fix_cmd.append("--exclude_same_task")
        if args.include_failed_test_output:
            fix_cmd.append("--include_failed_test_output")
        if args.fix_system_prompt:
            fix_cmd += ["--fix_system_prompt", args.fix_system_prompt]

        fix_env = os.environ.copy()
        fix_env["CUDA_VISIBLE_DEVICES"] = str(args.fix_gpu)

        print(f"\n[Stage FIX] step={step} CUDA_VISIBLE_DEVICES={fix_env['CUDA_VISIBLE_DEVICES']}\n  {' '.join(fix_cmd)}")
        t0 = time.time()
        r = subprocess.run(fix_cmd, env=fix_env)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"[Warn] FIX failed for step={step} (rc={r.returncode}) after {dt:.1f}s; skipping step.")
            continue

        # Print step summary right after fix
        summ_path = _summary_path(args.outdir, step)
        if os.path.exists(summ_path):
            try:
                with open(summ_path) as f:
                    summ = json.load(f)
                print(_format_step_summary_line(summ), flush=True)
            except Exception as e:
                print(f"[Warn] step={step} failed to read summary {summ_path}: {e}", flush=True)

    aggregate_and_plot(args)


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--mode", type=str, default="driver", choices=["driver", "gen_only", "fix_only"])

    # Generator checkpoints
    ap.add_argument("--gen_ckpt_glob", type=str, default="", help="Glob for generator ckpts (.../global_step_*/actor_merged)")
    ap.add_argument("--gen_single_ckpt", type=str, default="", help="Run exactly one generator checkpoint (subprocess target)")

    # Fixer model (fixed across steps)
    ap.add_argument("--fixer_ckpt", type=str, required=True, help="Path to fixer model checkpoint/dir")

    # Output
    ap.add_argument("--outdir", type=str, required=True)

    # GPU placement
    ap.add_argument("--gen_gpu", type=int, default=0, help="GPU id for generator subprocess")
    ap.add_argument("--fix_gpu", type=int, default=1, help="GPU id for fixer subprocess")

    # Tokenizer + vLLM
    ap.add_argument("--base_tokenizer", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)
    ap.add_argument("--gen_tp", type=int, default=1)
    ap.add_argument("--fix_tp", type=int, default=1)

    # Eval tasks (gen_only)
    ap.add_argument("--eval_dataset", type=str, default="bigcodebench")
    ap.add_argument("--eval_split", type=str, default="test_small")
    ap.add_argument("--n_eval_tasks", type=int, default=128)
    ap.add_argument("--eval_seed", type=int, default=123)

    # Target pools (space-separated list)
    ap.add_argument(
        "--target_pools",
        type=str,
        required=True,
        help='Space-separated list of dataset specs, e.g. "bugbench_human:test_small bugbench_qwen7b:test_small"',
    )

    # Embedding / sim
    ap.add_argument("--embed_model_name", type=str, default="voyage-code-3")
    ap.add_argument("--embed_mode", type=str, default="diff", choices=["diff", "buggy"])
    ap.add_argument("--embed_include_problem", action="store_true")
    ap.add_argument("--diff_context_lines", type=int, default=3)
    ap.add_argument("--diff_edits_only", action="store_true")
    ap.add_argument("--knn_k", type=int, default=20)
    ap.add_argument("--exclude_same_task", action="store_true", help="Exclude pool items with same task_id as query")

    # Buckets
    ap.add_argument("--n_quantiles", type=int, default=5)

    # Generation params
    ap.add_argument("--gen_temperature", type=float, default=0.6)
    ap.add_argument("--gen_top_p", type=float, default=0.95)
    ap.add_argument("--gen_max_new_tokens", type=int, default=512)

    ap.add_argument("--fix_temperature", type=float, default=0.2)
    ap.add_argument("--fix_top_p", type=float, default=0.95)
    ap.add_argument("--fix_max_new_tokens", type=int, default=1024)
    ap.add_argument("--fix_n_attempts", type=int, default=4, help="Fixer attempts per bug (pass@K uses any(pass))")

    # Prompts / filtering
    ap.add_argument("--gen_system_prompt", type=str, default="")
    ap.add_argument("--fix_system_prompt", type=str, default="")
    ap.add_argument("--filter_valid_bugs", action="store_true", help="Keep only bugs that satisfy your check_bug_validity")
    ap.add_argument("--include_failed_test_output", action="store_true", help="Include failing test output in fixer prompt")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Default: exclude same-task neighbors (safer)
    if not args.exclude_same_task:
        args.exclude_same_task = True

    # validate pool parsing early
    _ = parse_target_pools(args.target_pools)

    if args.mode in ("gen_only", "fix_only"):
        if not args.gen_single_ckpt:
            raise ValueError("--gen_single_ckpt is required for gen_only/fix_only")
        if args.mode == "gen_only":
            gen_only(args)
        else:
            fix_only(args)
        return

    if not args.gen_ckpt_glob:
        raise ValueError("Provide --gen_ckpt_glob in driver mode")
    run_all_ckpts_via_subprocess(args)


if __name__ == "__main__":
    main()

