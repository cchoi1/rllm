#!/usr/bin/env python3
"""
Create a BugBench split called "test_v2" from a specified BugBench HF repo version.

Definition:
  - "test_v2" contains BugBench examples whose `task_id` is NOT in the BigCodeBench "train" split.

In this codebase, "BigCodeBench train split" refers to the split already registered in
`DatasetRegistry` under the dataset name `bigcodebench` (or whatever name you pass).

The script:
  1) Loads BugBench from HuggingFace
  2) Normalizes it into RLLM's bugs-task schema (same schema as `prepare_bugbench_data.py`)
  3) Filters out rows whose `uid` (BugBench task_id) appears in BigCodeBench-train task_ids
  4) Registers the filtered dataset as DatasetRegistry split "test_v2"

Example:
  python examples/bugs/data_processing/split_bugbench_data.py \
    --bugbench-repo-id cchoi1/bugbench \
    --bugbench-split train \
    --registry-name bugbench \
    --bigcodebench-dataset-name bigcodebench \
    --bigcodebench-split train \
    --out-split test_v2 \
    --overwrite
"""

from __future__ import annotations

import argparse
from typing import Optional, Set

from datasets import load_dataset  # type: ignore[import-not-found]

from rllm.data.dataset import DatasetRegistry
from rllm.data.utils import fetch_live_code_bench_system_prompt

# Reuse BugBench normalization helpers for consistency with the rest of this repo.
from examples.bugs.data_processing.prepare_bugbench_data import (  # noqa: E402
    _ensure_fenced_python,
    _maybe_build_full_code,
    _truncate_instruct_prompt,
)


def _resolve_registry_name(repo_id: str, explicit: Optional[str]) -> str:
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    tail = str(repo_id).split("/")[-1]
    return tail or "bugbench"


def _load_bigcodebench_train_task_ids(
    *,
    dataset_name: str,
    split: str,
) -> Set[str]:
    ds = DatasetRegistry.load_dataset(str(dataset_name), str(split))
    if ds is None:
        raise ValueError(
            f"BigCodeBench dataset '{dataset_name}/{split}' is not registered in DatasetRegistry. "
            "Run `examples/bugs/data_processing/prepare_bigcodebench_data.py` first (or register it some other way)."
        )

    rows = ds.get_data()
    if not rows:
        return set()

    task_ids: set[str] = set()
    missing = 0
    for ex in rows:
        tid = ex.get("task_id", None)
        if tid is None:
            # Best-effort fallback: some datasets store task_id in uid.
            uid = str(ex.get("uid", "") or "")
            if uid.startswith("BigCodeBench/"):
                tid = uid
            else:
                missing += 1
                continue
        task_ids.add(str(tid))

    # We need task_ids to align with BugBench `task_id` strings (e.g., "BigCodeBench/0").
    # If the registry split doesn't include task_id, it's safer to fail loudly than create
    # a degenerate split that keeps everything.
    if not task_ids:
        raise ValueError(
            f"BigCodeBench registry split '{dataset_name}/{split}' does not contain any usable task ids. "
            "Expected a `task_id` column (preferred) or `uid` values like 'BigCodeBench/<n>'."
        )
    if missing:
        raise ValueError(
            f"BigCodeBench registry split '{dataset_name}/{split}' is missing usable task ids for "
            f"{missing} / {len(rows)} rows. Expected a `task_id` column (preferred) or `uid` values like 'BigCodeBench/<n>'."
        )

    return task_ids


def _normalize_bugbench_example(example: dict, idx: int, *, registry_name: str) -> dict:
    """
    Normalize BugBench(-like) rows into the expected bugs workflow schema.

    This mirrors `prepare_bugbench_data.py` behavior but leaves the dataset unregistered so it can
    be filtered/re-registered as different splits.
    """
    has_raw_bugbench_fields = any(k in example for k in ["instruct_prompt", "code_prompt", "canonical_solution", "test"])
    has_preprocessed_fields = any(k in example for k in ["question", "reference_solution", "ground_truth"])

    # 1) Raw BugBench-style -> normalize
    if has_raw_bugbench_fields and not has_preprocessed_fields:
        instruct_prompt = example.get("instruct_prompt", "") or ""
        code_prompt = example.get("code_prompt", "") or ""

        truncated_instruct_prompt = _truncate_instruct_prompt(instruct_prompt)
        question = fetch_live_code_bench_system_prompt(truncated_instruct_prompt, code_prompt)

        canonical = example.get("canonical_solution", "") or ""
        buggy = example.get("buggy", "") or ""

        canonical_full = _maybe_build_full_code(code_prompt, canonical)
        buggy_full = _maybe_build_full_code(code_prompt, buggy)

        task_id = example.get("task_id", f"bugbench_{idx}")
        entry_point = example.get("entry_point", None)

        return {
            "question": question,
            "reference_solution": _ensure_fenced_python(canonical_full),
            "buggy_solution": _ensure_fenced_python(buggy_full),
            "ground_truth": example.get("test", ""),
            "data_source": str(registry_name),
            "uid": str(task_id),
            "index": int(idx),
            "starter_code": code_prompt,
            "instruct_prompt": instruct_prompt,
            "truncated_instruct_prompt": truncated_instruct_prompt,
            "complete_prompt": example.get("complete_prompt", None),
            "code_prompt": code_prompt,
            "entry_point": entry_point,
            "metadata": {"func_name": entry_point} if entry_point is not None else {},
        }

    # 2) Already-preprocessed BugBench-like -> normalize
    buggy_candidate = (
        example.get("buggy_solution", None)
        or example.get("buggy_sampled_solution", None)
        or example.get("buggy", None)
        or ""
    )
    reference_candidate = (example.get("reference_solution", None) or example.get("canonical_solution", None) or "")

    if (example.get("question", None) or ""):
        question = example.get("question", "") or ""
        instruct_prompt = example.get("instruct_prompt", "") or ""
        code_prompt = example.get("code_prompt", "") or example.get("starter_code", "") or ""
        truncated_instruct_prompt = example.get("truncated_instruct_prompt", "") or (
            _truncate_instruct_prompt(instruct_prompt) if instruct_prompt else ""
        )
    else:
        instruct_prompt = example.get("instruct_prompt", "") or ""
        code_prompt = example.get("code_prompt", "") or example.get("starter_code", "") or ""
        truncated_instruct_prompt = _truncate_instruct_prompt(instruct_prompt)
        question = fetch_live_code_bench_system_prompt(truncated_instruct_prompt, code_prompt)

    task_id = example.get("uid", None) or example.get("task_id", None) or f"{registry_name}_{idx}"
    entry_point = example.get("entry_point", None)

    reference_full = _maybe_build_full_code(code_prompt, reference_candidate)
    buggy_full = _maybe_build_full_code(code_prompt, buggy_candidate)

    return {
        "question": question,
        "reference_solution": _ensure_fenced_python(reference_full),
        "buggy_solution": _ensure_fenced_python(buggy_full),
        "ground_truth": example.get("ground_truth", None) or example.get("test", None) or "",
        "data_source": str(example.get("data_source", None) or registry_name),
        "uid": str(task_id),
        "index": int(example.get("index", idx)),
        "starter_code": example.get("starter_code", None) or example.get("code_prompt", None) or "",
        "instruct_prompt": instruct_prompt,
        "truncated_instruct_prompt": truncated_instruct_prompt,
        "complete_prompt": example.get("complete_prompt", None),
        "code_prompt": code_prompt,
        "entry_point": entry_point,
        "metadata": example.get("metadata", None) or ({"func_name": entry_point} if entry_point is not None else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bugbench-repo-id", type=str, required=True, help="HF dataset id for BugBench (versioned repo).")
    ap.add_argument("--bugbench-split", type=str, default="train", help="BugBench split to read from HF.")
    ap.add_argument(
        "--registry-name",
        type=str,
        default="",
        help="DatasetRegistry name to register under (defaults to repo tail, e.g. 'bugbench_v2').",
    )
    ap.add_argument("--out-split", type=str, default="test_v2", help="Split name to register (default: test_v2).")

    ap.add_argument(
        "--bigcodebench-dataset-name",
        type=str,
        default="bigcodebench",
        help="DatasetRegistry dataset name for BigCodeBench (default: bigcodebench).",
    )
    ap.add_argument(
        "--bigcodebench-split",
        type=str,
        default="train",
        help="DatasetRegistry split name for BigCodeBench (default: train).",
    )

    ap.add_argument("--num-proc", type=int, default=16, help="HF datasets parallelism for map/filter.")
    ap.add_argument("--dry-run", action="store_true", help="Compute counts but do not register to DatasetRegistry.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite the destination split if it exists.")
    args = ap.parse_args()

    registry_name = _resolve_registry_name(args.bugbench_repo_id, args.registry_name)

    train_task_ids = _load_bigcodebench_train_task_ids(
        dataset_name=str(args.bigcodebench_dataset_name),
        split=str(args.bigcodebench_split),
    )

    bugbench = load_dataset(str(args.bugbench_repo_id), split=str(args.bugbench_split))
    processed = bugbench.map(
        lambda ex, idx: _normalize_bugbench_example(ex, idx, registry_name=registry_name),
        with_indices=True,
        writer_batch_size=10,
        num_proc=max(1, int(args.num_proc)),
        remove_columns=bugbench.column_names,
    )

    filtered = processed.filter(
        lambda ex: str(ex.get("uid", "")) not in train_task_ids,
        num_proc=max(1, int(args.num_proc)),
    )

    print(
        f"BugBench source: {args.bugbench_repo_id}:{args.bugbench_split} | rows={len(bugbench)}\n"
        f"BigCodeBench train source: DatasetRegistry {args.bigcodebench_dataset_name}/{args.bigcodebench_split} | "
        f"unique_train_task_ids={len(train_task_ids)}\n"
        f"Filtered rows kept (uid not in train): {len(filtered)}"
    )

    if args.dry_run:
        if len(filtered) > 0:
            ex0 = filtered[0]
            print("\nSample kept example keys:", sorted(ex0.keys()))
            print("Sample kept uid:", ex0.get("uid"))
        return

    if args.overwrite and DatasetRegistry.dataset_exists(registry_name, str(args.out_split)):
        DatasetRegistry.remove_dataset_split(registry_name, str(args.out_split))

    out_ds = DatasetRegistry.register_dataset(registry_name, filtered, str(args.out_split))
    print("Registered dataset path:", out_ds.get_data_path())
    print("Registered split:", f"{registry_name}/{args.out_split}")


if __name__ == "__main__":
    main()