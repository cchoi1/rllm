"""Filter BugBench by dropping known-problematic task_ids and push to HF.

Usage:
  python examples/bugs/data_processing/filter_bugbench_data.py \\
    --source_repo zeynebnk/bugbench \\
    --splits train \\
    --repo_id cchoi1/bugbench

If you are not logged in via `huggingface-cli login`, pass `--token` or set
`HF_TOKEN` / `HUGGINGFACEHUB_API_TOKEN`.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Iterable, Set

from datasets import Dataset, DatasetDict, load_dataset


INVALID_TASK_IDS: Set[str] = {
    f"BigCodeBench/{task_id}"
    for task_id in [
        111,
        115,
        205,
        221,
        245,
        276,
        363,
        577,
        578,
        579,
        590,
        634,
        657,
        736,
        762,
        764,
        990,
        1005,
    ]
}


def _parse_splits(s: str) -> Iterable[str]:
    # Accept comma-separated or repeated usage (argparse will pass string).
    for part in (s or "").split(","):
        part = part.strip()
        if part:
            yield part


def _filter_split(ds: Dataset, invalid_task_ids: Set[str]) -> Dataset:
    return ds.filter(lambda ex: (ex.get("task_id") not in invalid_task_ids))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_repo", default="zeynebnk/bugbench")
    ap.add_argument("--splits", default="train", help="comma-separated (e.g. train,validation,test)")
    ap.add_argument("--repo_id", default="cchoi1/bugbench")
    ap.add_argument("--config_name", default="default")
    ap.add_argument("--private", action="store_true")
    ap.add_argument(
        "--token",
        default=None,
        help="HF token; if omitted uses HF_TOKEN / HUGGINGFACEHUB_API_TOKEN or cached login.",
    )
    ap.add_argument("--dry_run", action="store_true", help="filter and report, but don't push")
    args = ap.parse_args()

    token = (
        args.token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        or None
    )

    out: Dict[str, Dataset] = {}
    for split in _parse_splits(args.splits):
        ds = load_dataset(args.source_repo, split=split)
        before = len(ds)
        ds_f = _filter_split(ds, INVALID_TASK_IDS)
        after = len(ds_f)
        removed = before - after
        print(f"[{split}] before={before} after={after} removed={removed}")
        out[split] = ds_f

    if args.dry_run:
        return

    dd = DatasetDict(out)
    dd.push_to_hub(
        args.repo_id,
        config_name=args.config_name,
        private=args.private,
        token=token,
    )
    print(f"Pushed filtered dataset to {args.repo_id!r} (config={args.config_name!r}).")


if __name__ == "__main__":
    main()