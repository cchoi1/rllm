#!/usr/bin/env python3
"""
examples/bugs_refactor/analyze_selfplay_auc.py

ROC-AUC separability diagnostic: "generated bugs" vs "target pool bugs" using frozen embeddings.

For each checkpoint:
  1) Sample N synthetic bugs per eval task prompt (e.g., BigCodeBench test_small)
  2) Embed generated bugs (diff or buggy) using CodeEmbedder (e.g., voyage-code-3)
  3) Embed target pool buggy solutions from one or more BugBench splits
  4) Compute ROC-AUC for separating {generated} vs {target} using a SIMPLE, training-free linear score:
        score(x) = w^T x,  w = mean(gen) - mean(target)
     and AUC computed via the Mann–Whitney rank statistic (no sklearn dependency).

Outputs:
  - per-step detailed JSON:   outdir/auc_step{step}.json
  - line-delimited summary:  outdir/auc_summary.jsonl  (append per checkpoint)
  - multi-ckpt aggregate:    outdir/summary.json       (when using --ckpt_glob)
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
from typing import Any, Dict, List, Tuple

import numpy as np

from rllm.data.dataset import DatasetRegistry
from examples.bugs.prompts import _build_bug_generator_prompt
from examples.bugs_refactor.utils import (
    _get_problem,
    _get_reference_solution,
)
from examples.bugs.code_embedding import (
    CodeEmbeddingConfig,
    CodeEmbedder,
    build_embedding_text_for_bug,
)

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


# -------------------------
# Parsing / utils
# -------------------------

def parse_specs_space_sep(spec_str: str) -> List[Tuple[str, str]]:
    """Parse: 'ds:split ds2:split2' or 'ds:split,ds2:split2' -> [(ds, split), ...]."""
    if not spec_str:
        return []
    s = spec_str.strip().replace(",", " ")
    out: List[Tuple[str, str]] = []
    for item in s.split():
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


def _task_uid(task: Dict[str, Any], fallback: str = "") -> str:
    return str(task.get("task_id") or task.get("uid") or task.get("index") or fallback)


# -------------------------
# Optional edit-lines-only diff monkeypatch
# -------------------------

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
# Dataset loading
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


def get_buggy_code_from_task(t: Dict[str, Any]) -> str:
    return (t.get("buggy_solution") or t.get("buggy") or t.get("buggy_code") or "").strip()


# -------------------------
# AUC computation (no sklearn)
# -------------------------

def auc_from_scores(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    ROC-AUC via Mann–Whitney U using average ranks (handles ties).
    y_true: 1 for positive class (generated), 0 for negative (target).
    """
    y_true = y_true.astype(np.int32)
    scores = scores.astype(np.float64)

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores)
    ranks = np.empty_like(scores, dtype=np.float64)

    sorted_scores = scores[order]
    i = 0
    rank = 1.0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = (rank + (rank + (j - i) - 1.0)) / 2.0
        ranks[order[i:j]] = avg_rank
        rank += (j - i)
        i = j

    rank_sum_pos = float(ranks[y_true == 1].sum())
    U = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = U / (n_pos * n_neg)
    return float(auc)


def linear_sep_auc(gen_embs: np.ndarray, tgt_embs: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """
    Training-free linear direction:
      w = mean(gen) - mean(tgt)
      score(x) = w^T x
    Uses L2-normalized embeddings so dot products are well-behaved.
    """
    if gen_embs.size == 0 or tgt_embs.size == 0:
        return float("nan"), {}

    mu_g = gen_embs.mean(axis=0)
    mu_t = tgt_embs.mean(axis=0)
    w = mu_g - mu_t

    w_norm = float(np.linalg.norm(w) + 1e-12)

    X = np.concatenate([gen_embs, tgt_embs], axis=0)
    y = np.concatenate([np.ones(len(gen_embs)), np.zeros(len(tgt_embs))], axis=0)
    scores = (X @ w) / w_norm

    auc = auc_from_scores(y, scores)
    diag = {
        "w_norm": w_norm,
        "score_mean_gen": float(scores[: len(gen_embs)].mean()),
        "score_mean_tgt": float(scores[len(gen_embs):].mean()),
    }
    return auc, diag


# -------------------------
# Embedding helpers
# -------------------------

def build_embedder(args: argparse.Namespace) -> CodeEmbedder:
    emb_cfg = CodeEmbeddingConfig(
        enabled=True,
        reward_weight=1.0,
        model_name=str(args.embed_model_name),
        embed_mode=str(args.embed_mode),
        include_problem=bool(args.embed_include_problem),
        top_k=1,
    )
    if hasattr(emb_cfg, "diff_context_lines"):
        emb_cfg.diff_context_lines = int(args.diff_context_lines)
    return CodeEmbedder(emb_cfg)


def embed_bug_texts(
    *,
    embedder: CodeEmbedder,
    tasks: List[Dict[str, Any]],
    buggy_codes: List[str],
) -> np.ndarray:
    cfg = embedder.config
    texts: List[str] = []
    for t, bug in zip(tasks, buggy_codes):
        problem = (_get_problem(t) or "").strip()
        correct = (_get_reference_solution(t) or "").strip()
        emb_text = build_embedding_text_for_bug(
            problem=problem,
            buggy_code=bug,
            correct_code=correct or None,
            cfg=cfg,
        )
        texts.append(emb_text)

    embs = embedder.embed(texts, input_type="document").astype(np.float32)
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    return embs


# -------------------------
# Core single-ckpt runner
# -------------------------

def run_single_ckpt(args: argparse.Namespace) -> Dict[str, Any]:
    os.makedirs(args.outdir, exist_ok=True)
    maybe_monkeypatch_edit_only_diff(bool(args.diff_edits_only))

    # Load eval tasks (requested)
    eval_ds = DatasetRegistry.load_dataset(args.eval_dataset, args.eval_split)
    if eval_ds is None:
        raise ValueError(f"Eval dataset not found: {args.eval_dataset}:{args.eval_split}")
    all_eval = list(eval_ds.get_data())

    rng = random.Random(args.eval_seed)
    idx = list(range(len(all_eval)))
    rng.shuffle(idx)
    eval_tasks = [all_eval[i] for i in idx[: args.n_eval_tasks]]
    print(f"[Eval] {args.eval_dataset}:{args.eval_split} -> requested {len(eval_tasks)} tasks (seed={args.eval_seed})")

    # Build tokenizer (for chat template)
    tokenizer = AutoTokenizer.from_pretrained(args.base_tokenizer, trust_remote_code=True)

    # Build prompts, skipping tasks with no reference solution
    kept_eval_tasks: List[Dict[str, Any]] = []
    kept_prompts: List[str] = []
    for t in eval_tasks:
        problem = _get_problem(t)
        correct = _get_reference_solution(t)
        if not correct:
            continue
        p = _build_bug_generator_prompt(problem, correct)
        msgs = [{"role": "user", "content": p}]
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        kept_eval_tasks.append(t)
        kept_prompts.append(prompt_str)

    n_eval_tasks_used = len(kept_eval_tasks)
    if n_eval_tasks_used == 0:
        raise RuntimeError("0 eval tasks had reference solutions; cannot generate bugs.")
    eval_task_ids_used = {_task_uid(t, fallback=str(i)) for i, t in enumerate(kept_eval_tasks)}
    print(f"[Eval] used {n_eval_tasks_used}/{len(eval_tasks)} tasks after skipping missing reference solutions")

    # Build target pools (per-source)
    target_specs = parse_specs_space_sep(args.target_pools)
    if not target_specs:
        raise ValueError(
            "Provide --target_pools (e.g., 'bugbench_human:test_small bugbench_qwen7b_sampled:test_small')"
        )
    all_target_tasks = load_tasks_from_specs(target_specs)

    pool_by_source: Dict[str, List[Dict[str, Any]]] = {}
    for t in all_target_tasks:
        src = f"{t.get('__source_ds','')}:{t.get('__source_split','')}"
        bug = get_buggy_code_from_task(t)
        if not bug:
            continue
        tid = _task_uid(t, fallback="")
        if args.exclude_same_task and tid in eval_task_ids_used:
            continue
        pool_by_source.setdefault(src, []).append(t)

    # Optionally cap per source
    if args.max_target_per_source > 0:
        for src, lst in list(pool_by_source.items()):
            if len(lst) > args.max_target_per_source:
                rng2 = random.Random(args.target_seed + (hash(src) % 100000))
                rng2.shuffle(lst)
                pool_by_source[src] = lst[: args.max_target_per_source]

    sources = sorted(pool_by_source.keys())
    n_tgt_total = sum(len(v) for v in pool_by_source.values())
    print(f"[Target] sources={len(sources)} total={n_tgt_total} (exclude_same_task={args.exclude_same_task})")
    if n_tgt_total == 0:
        raise RuntimeError(
            "Target pools produced 0 usable buggy examples. "
            "Check splits / buggy_solution fields / exclude_same_task."
        )

    # Build embedder
    embedder = build_embedder(args)

    step = extract_step(args.single_ckpt)
    ckpt = args.single_ckpt
    print(f"\n=== [AUC] step={step} ckpt={ckpt} ===")

    # vLLM generate N bugs per task
    llm = LLM(
        model=ckpt,
        tokenizer=args.base_tokenizer,
        tensor_parallel_size=int(args.tp),
        max_model_len=int(args.max_model_len),
        gpu_memory_utilization=float(args.gpu_mem_util),
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=float(args.gen_temperature),
        top_p=float(args.gen_top_p),
        max_tokens=int(args.gen_max_new_tokens),
        n=int(args.n_gen_per_task),
    )

    outs = llm.generate(kept_prompts, sp)

    # Expand to N samples per task (each sample is its own generated example)
    gen_bugs: List[str] = []
    gen_tasks: List[Dict[str, Any]] = []
    for t, o in zip(kept_eval_tasks, outs):
        if not getattr(o, "outputs", None):
            continue
        for out_i in o.outputs:  # length should be n_gen_per_task
            txt = out_i.text or ""
            bug = strip_code_fences(txt)
            if bug.strip():
                gen_bugs.append(bug)
                gen_tasks.append(t)

    n_gen_total = len(gen_bugs)
    if n_gen_total == 0:
        raise RuntimeError("Generated 0 bugs (all generations empty?).")

    # Optional sanity check (don’t crash if vLLM returns fewer; just warn)
    expected = n_eval_tasks_used * int(args.n_gen_per_task)
    if n_gen_total != expected:
        print(f"[Warn] n_gen_total={n_gen_total} != expected={expected} (eval_used*n_gen_per_task). vLLM may have returned fewer outputs.")

    # Embed generated bugs
    gen_embs = embed_bug_texts(embedder=embedder, tasks=gen_tasks, buggy_codes=gen_bugs)

    # Embed targets per source (and combined), then compute AUCs
    auc_per_source: Dict[str, Any] = {}
    tgt_embs_all: List[np.ndarray] = []
    for src in sources:
        ts = pool_by_source[src]
        bugs = [get_buggy_code_from_task(t) for t in ts]
        tgt_embs = embed_bug_texts(embedder=embedder, tasks=ts, buggy_codes=bugs)
        tgt_embs_all.append(tgt_embs)

        auc, diag = linear_sep_auc(gen_embs, tgt_embs)
        auc_per_source[src] = {
            "auc": float(auc),
            "n_target": int(len(ts)),
            "diag": diag,
        }

    tgt_embs_combined = np.concatenate(tgt_embs_all, axis=0)
    auc_combined, diag_combined = linear_sep_auc(gen_embs, tgt_embs_combined)

    out = {
        "step": int(step),
        "ckpt": ckpt,
        "eval": {
            "dataset": args.eval_dataset,
            "split": args.eval_split,
            "n_eval_tasks_requested": int(args.n_eval_tasks),
            "n_eval_tasks_used": int(n_eval_tasks_used),
            "n_gen_per_task": int(args.n_gen_per_task),
            "n_gen_total": int(n_gen_total),
            "seed": int(args.eval_seed),
        },
        "target": {
            "specs": args.target_pools,
            "exclude_same_task": bool(args.exclude_same_task),
            "max_target_per_source": int(args.max_target_per_source),
            "n_target_total": int(len(tgt_embs_combined)),
            "sources": sources,
        },
        "embed": {
            "model_name": str(args.embed_model_name),
            "mode": str(args.embed_mode),
            "diff_context_lines": int(args.diff_context_lines),
            "diff_edits_only": bool(args.diff_edits_only),
            "include_problem": bool(args.embed_include_problem),
        },
        "auc": {
            "combined": {
                "auc": float(auc_combined),
                "diag": diag_combined,
                "n_target": int(len(tgt_embs_combined)),
            },
            "per_source": auc_per_source,
        },
    }

    detail_path = os.path.join(args.outdir, f"auc_step{step}.json")
    with open(detail_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {detail_path}")

    summary_row = {
        "step": int(step),
        "ckpt": ckpt,
        "auc_combined": float(auc_combined),
        "n_eval_tasks_used": int(n_eval_tasks_used),
        "n_gen_per_task": int(args.n_gen_per_task),
        "n_gen_total": int(n_gen_total),
        "n_target": int(len(tgt_embs_combined)),
        **{f"auc_{src}": float(auc_per_source[src]["auc"]) for src in sources},
    }

    summary_path = os.path.join(args.outdir, "auc_summary.jsonl")
    with open(summary_path, "a") as f:
        f.write(json.dumps(summary_row) + "\n")
    print(f"[Appended] {summary_path}")

    print(
        f"[AUC] step={step} combined={auc_combined:.4f}  "
        f"(eval_used={n_eval_tasks_used}, gen_total={n_gen_total} = eval_used*{args.n_gen_per_task}, "
        f"tgt={len(tgt_embs_combined)})"
    )

    return summary_row


# -------------------------
# Multi-ckpt driver (subprocess per ckpt)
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
            sys.executable, "-m", "examples.bugs_refactor.analyze_selfplay_auc",
            "--mode", "single",
            "--single_ckpt", ckpt,
            "--outdir", args.outdir,
            "--base_tokenizer", args.base_tokenizer,
            "--tp", str(args.tp),
            "--max_model_len", str(args.max_model_len),
            "--gpu_mem_util", str(args.gpu_mem_util),
            "--eval_dataset", args.eval_dataset,
            "--eval_split", args.eval_split,
            "--n_eval_tasks", str(args.n_eval_tasks),
            "--eval_seed", str(args.eval_seed),
            "--target_pools", args.target_pools,
            "--target_seed", str(args.target_seed),
            "--max_target_per_source", str(args.max_target_per_source),
            "--embed_model_name", args.embed_model_name,
            "--embed_mode", args.embed_mode,
            "--diff_context_lines", str(args.diff_context_lines),
            "--gen_temperature", str(args.gen_temperature),
            "--gen_top_p", str(args.gen_top_p),
            "--gen_max_new_tokens", str(args.gen_max_new_tokens),
            "--n_gen_per_task", str(args.n_gen_per_task),
        ]
        if args.embed_include_problem:
            cmd.append("--embed_include_problem")
        if args.diff_edits_only:
            cmd.append("--diff_edits_only")
        if args.exclude_same_task:
            cmd.append("--exclude_same_task")

        print(f"\n[Subprocess] step={step} ckpt={ckpt}\n  {' '.join(cmd)}")
        t0 = time.time()
        r = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f"[Warn] Subprocess failed for step={step} (rc={r.returncode}); skipping.")
            continue

        detail_path = os.path.join(args.outdir, f"auc_step{step}.json")
        if os.path.exists(detail_path):
            with open(detail_path) as f:
                out = json.load(f)
            results.append({
                "step": int(step),
                "auc_combined": float(out["auc"]["combined"]["auc"]),
                "n_eval_tasks_used": int(out["eval"]["n_eval_tasks_used"]),
                "n_gen_per_task": int(out["eval"]["n_gen_per_task"]),
                "n_gen_total": int(out["eval"]["n_gen_total"]),
                "n_target": int(out["auc"]["combined"]["n_target"]),
                "wall_time_sec": float(dt),
            })

    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(sorted(results, key=lambda d: d["step"]), f, indent=2)
    print(f"\n[Saved] {summary_path}")


# -------------------------
# Main
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--mode", type=str, default="driver", choices=["driver", "single"])

    ap.add_argument("--ckpt_glob", type=str, default="")
    ap.add_argument("--single_ckpt", type=str, default="")

    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--base_tokenizer", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem_util", type=float, default=0.85)

    # Generation params
    ap.add_argument("--gen_temperature", type=float, default=0.6)
    ap.add_argument("--gen_top_p", type=float, default=0.95)
    ap.add_argument("--gen_max_new_tokens", type=int, default=512)
    ap.add_argument("--n_gen_per_task", type=int, default=1, help="Number of synthetic bugs to sample per eval task prompt")

    # Eval tasks
    ap.add_argument("--eval_dataset", type=str, default="bigcodebench")
    ap.add_argument("--eval_split", type=str, default="test_small")
    ap.add_argument("--n_eval_tasks", type=int, default=128)
    ap.add_argument("--eval_seed", type=int, default=123)

    # Target pools
    ap.add_argument(
        "--target_pools",
        type=str,
        required=True,
        help='Space or comma separated, e.g. "bugbench_human:test_small bugbench_qwen7b_sampled:test_small bugbench_gpt-oss-20b_sampled:test_small"',
    )
    ap.add_argument("--exclude_same_task", action="store_true", help="Drop target pool items whose task_id matches any USED eval task_id")
    ap.add_argument("--target_seed", type=int, default=123)
    ap.add_argument("--max_target_per_source", type=int, default=0, help="0 = no cap; else randomly cap per source")

    # Embedding config
    ap.add_argument("--embed_model_name", type=str, default="voyage-code-3")
    ap.add_argument("--embed_mode", type=str, default="diff", choices=["diff", "buggy"])
    ap.add_argument("--embed_include_problem", action="store_true")
    ap.add_argument("--diff_context_lines", type=int, default=0)
    ap.add_argument("--diff_edits_only", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.mode == "single":
        if not args.single_ckpt:
            raise ValueError("mode=single requires --single_ckpt")
        run_single_ckpt(args)
        return

    if not args.ckpt_glob:
        if not args.single_ckpt:
            raise ValueError("Provide --ckpt_glob or --single_ckpt")
        args.mode = "single"
        run_single_ckpt(args)
        return

    run_all_ckpts_via_subprocess(args)


if __name__ == "__main__":
    main()

