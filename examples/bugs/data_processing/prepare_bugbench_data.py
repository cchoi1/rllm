#!/usr/bin/env python3
"""
Preprocess a BugBench-style dataset (from HuggingFace `repo_id`) into the same task format
your workflow expects (filtering out excluded task ids), then split/register it into TRAIN/TEST
based on BigCodeBench task_id membership (for experiments that train on part of BigCodeBench):

  - if uid in DatasetRegistry.load_dataset(bigcodebench_registry_name, bigcodebench_test_split):
        -> register as {registry_name}/test
  - elif uid in DatasetRegistry.load_dataset(bigcodebench_registry_name, bigcodebench_train_split):
        -> register as {registry_name}/train
  - entire dataset
        -> register as {registry_name}/test_all

Additionally:
  - Always registers {registry_name}/test_all containing the full processed dataset.
  - Optionally pushes HF splits {train, test, test_all} back to the ORIGINAL HF repo (`repo_id`)
    (this overwrites those splits in that repo).

NOTE: To push, you must be authenticated (e.g. `huggingface-cli login`).
"""

import json
import re
import argparse
from typing import Optional, Tuple, Set, Any

from datasets import load_dataset, DatasetDict

from rllm.data.dataset import DatasetRegistry
from rllm.data.utils import fetch_live_code_bench_system_prompt


def _truncate_instruct_prompt(instruct_prompt: str) -> str:
    pattern = r"You should write self-contained code starting with\s*:?\s*"
    truncated = re.split(pattern, instruct_prompt or "", maxsplit=1)[0]
    return truncated.rstrip()


def _ensure_fenced_python(code: str) -> str:
    s = (code or "").strip("\n")
    if "```" in s:
        return s
    return f"```python\n{s}\n```"


def _maybe_build_full_code(code_prompt: str, solution_or_body: str) -> str:
    cp = (code_prompt or "").strip("\n")
    sol = (solution_or_body or "").strip("\n")

    sol_lower = sol.lstrip().lower()
    if "```" in sol or sol_lower.startswith("import ") or sol_lower.startswith("from ") or "def " in sol:
        return sol

    if cp:
        return cp + "\n" + sol
    return sol


def _extract_task_id(example: dict) -> Optional[str]:
    for k in ("uid", "task_id", "id", "problem_id", "name"):
        v = example.get(k, None)
        if v is not None and str(v).strip() != "":
            return str(v)
    return None


def _collect_task_ids_from_registry_dataset(ds: Any) -> Set[str]:
    # Fast path: HF Dataset-like objects
    task_ids = []
    for ex in ds:
        task_ids.append(ex["task_id"])
    return task_ids


def _get_uid(ex: dict) -> str:
    return str(ex.get("uid") or ex.get("task_id") or "")


def prepare_bugbench_data(
    *,
    repo_id: str,
    registry_name: str,
    bigcodebench_registry_name: str = "bigcodebench",
    bigcodebench_train_split: str = "train",
    bigcodebench_test_split: str = "test",
    excluded_indexes_file: str = "/nlp/scr/cchoi1/rllm/examples/bugs/data_processing/bigcodebench_excluded_indexes.json",
    push_to_hub: bool = True,
    push_repo_id: Optional[str] = None,  # defaults to repo_id (overwrite splits in original repo)
) -> Tuple[object, object, object]:
    if not repo_id:
        raise ValueError("repo_id must be a non-empty HuggingFace dataset id (e.g., 'cchoi1/bugbench').")
    if not registry_name:
        raise ValueError("registry_name must be non-empty (e.g., 'bugbench').")

    # --- Load excluded BigCodeBench indexes -> excluded task ids like "BigCodeBench/80"
    try:
        with open(excluded_indexes_file, "r") as f:
            excluded_indexes = json.load(f)["excluded_indexes"]["bigcodebench"]["v0.1.0_hf"]
        excluded_task_ids = {f"BigCodeBench/{idx}" for idx in excluded_indexes}
    except FileNotFoundError:
        print(f"[WARN] excluded_indexes_file not found: {excluded_indexes_file} (skipping exclusions)")
        excluded_task_ids = set()
    except Exception as e:
        raise RuntimeError(f"Failed to read excluded_indexes_file={excluded_indexes_file}: {e}") from e

    # --- Load HF dataset (assumes source split is "train")
    # raw = load_dataset(str(repo_id), split="train", revision="53284bff91d0cb563127b8c663e46695a60220db")
    raw = load_dataset(str(repo_id), split="test_all")
    print(f"[load] {repo_id} train split: n={len(raw)}")

    if excluded_task_ids:
        raw = raw.filter(lambda ex: _get_uid(ex) not in excluded_task_ids, num_proc=16)
        print(f"[filter] after excluded_task_ids: n={len(raw)}")

    def preprocess_fn(example, idx):
        # if excluded_task_ids and _get_uid(example) in excluded_task_ids:
        #     return None
        
        has_raw_bugbench_fields = any(
            k in example for k in ["instruct_prompt", "code_prompt", "canonical_solution", "test"]
        )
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

            task_id = example.get("task_id", f"{registry_name}_{idx}")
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
        reference_candidate = example.get("reference_solution", None) or example.get("canonical_solution", None) or ""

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

    processed_base = raw.map(
        preprocess_fn,
        with_indices=True,
        writer_batch_size=10,
        num_proc=16,
        remove_columns=raw.column_names,
    )

    # --- Load BigCodeBench splits and collect task_ids
    bcb_train = DatasetRegistry.load_dataset(str(bigcodebench_registry_name), str(bigcodebench_train_split))
    bcb_test = DatasetRegistry.load_dataset(str(bigcodebench_registry_name), str(bigcodebench_test_split))
    bcb_train_ids = set(_collect_task_ids_from_registry_dataset(bcb_train))
    bcb_test_ids = set(_collect_task_ids_from_registry_dataset(bcb_test))
    print(f"[bcb] train={len(bcb_train_ids)} test={len(bcb_test_ids)}")

    def add_bcb_split(ex):
        uid = str(ex.get("uid", ""))
        if uid in bcb_test_ids:
            ex["bcb_split"] = "test"
        elif uid in bcb_train_ids:
            ex["bcb_split"] = "train"
        else:
            ex["bcb_split"] = "other"
        return ex

    processed = processed_base.map(add_bcb_split, num_proc=16)

    train_ds = processed.filter(lambda ex: ex.get("bcb_split") == "train", num_proc=16)
    test_ds = processed.filter(lambda ex: ex.get("bcb_split") == "test", num_proc=16)
    other_ds = processed.filter(lambda ex: ex.get("bcb_split") == "other", num_proc=16)
    # Print task_ids in other_ds
    print(f"[other_ds] task_ids: {set([ex['uid'] for ex in other_ds])}")

    print(
        f"[split] {registry_name} train={len(train_ds)} test={len(test_ds)} test_all={len(processed)} "
        f"other(not in BCB train/test)={len(other_ds)}"
    )

    breakpoint()

    # --- Register in DatasetRegistry
    all_dataset = DatasetRegistry.register_dataset(str(registry_name), processed, "test_all")
    train_dataset = DatasetRegistry.register_dataset(str(registry_name), train_ds, "train")
    test_dataset = DatasetRegistry.register_dataset(str(registry_name), test_ds, "test")

    # --- Push splits back to HF (to the ORIGINAL repo by default)
    if push_to_hub:
        dst_repo = str(push_repo_id or repo_id)
        dd = DatasetDict({"train": train_ds, "test": test_ds, "test_all": processed})

        kwargs = {
            "repo_id": dst_repo,
        }

        print(f"[push_to_hub] Pushing splits {{train,test,test_all}} to {dst_repo} (OVERWRITES existing splits)")
        dd.push_to_hub(**kwargs)
        print("[push_to_hub] Done.")

    return train_dataset, test_dataset, all_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess BugBench(-like) HF dataset into RLLM format, split by BigCodeBench ids, register train/test/test_all, and push splits to HF."
    )
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--registry-name", type=str, required=True)

    parser.add_argument("--bigcodebench-registry-name", type=str, default="bigcodebench")
    parser.add_argument("--bigcodebench-train-split", type=str, default="train")
    parser.add_argument("--bigcodebench-test-split", type=str, default="test")

    parser.add_argument(
        "--excluded-indexes-file",
        type=str,
        default="/nlp/scr/cchoi1/rllm/examples/bugs/data_processing/bigcodebench_excluded_indexes.json",
    )

    # Push options
    parser.add_argument(
        "--no-push-to-hub",
        action="store_true",
        help="Disable pushing splits back to Hugging Face.",
    )
    parser.add_argument(
        "--push-repo-id",
        type=str,
        default=None,
        help="HF repo id to push to. Defaults to --repo-id (overwrites splits in the original repo).",
    )

    args = parser.parse_args()

    train_ds, test_ds, all_ds = prepare_bugbench_data(
        repo_id=args.repo_id,
        registry_name=args.registry_name,
        bigcodebench_registry_name=args.bigcodebench_registry_name,
        bigcodebench_train_split=args.bigcodebench_train_split,
        bigcodebench_test_split=args.bigcodebench_test_split,
        excluded_indexes_file=args.excluded_indexes_file,
        push_to_hub=not bool(args.no_push_to_hub),
        push_repo_id=args.push_repo_id,
    )

    print("Registry train path:", train_ds.get_data_path())
    print("Registry test  path:", test_ds.get_data_path())
    print("Registry all   path:", all_ds.get_data_path())