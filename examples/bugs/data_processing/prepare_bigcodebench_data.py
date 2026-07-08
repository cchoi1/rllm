# import re
# from datasets import load_dataset

# from rllm.data.dataset import DatasetRegistry
# from rllm.data.utils import fetch_live_code_bench_system_prompt

# def preprocess_fn(example, idx):
#     """
#     Bug generation / fixing task format needs to have the following keys:
#     - question: the problem description
#     - reference_solution: the reference solution code
#     - ground_truth: the test cases
#     - data_source: the dataset name
#     - uid: the unique identifier for the example
#     - index: the index of the example
#     - starter_code: the starter code
#     - metadata: the metadata for the example
#     """
#     # Remove everything starting from "You should write self-contained code starting with:" from instruct_prompt
#     # Use regex to handle variations in spacing and formatting
#     instruct_prompt = example["instruct_prompt"]
#     # Pattern matches "You should write self-contained code starting with" followed by optional colon and whitespace
#     pattern = r"You should write self-contained code starting with\s*:?\s*"
#     truncated_instruct_prompt = re.split(pattern, instruct_prompt, maxsplit=1)[0]
        
#     # Strip trailing whitespace and newlines
#     truncated_instruct_prompt = truncated_instruct_prompt.rstrip()
#     code_prompt = example["code_prompt"]
#     question = fetch_live_code_bench_system_prompt(truncated_instruct_prompt, code_prompt)
#     reference_solution = "```python\n" + example["code_prompt"] + "\n" + example["canonical_solution"] + "\n```"
#     return {
#         "question": question,
#         "reference_solution": reference_solution,
#         "ground_truth": example["test"],
#         "data_source": "bigcodebench",
#         "uid": f"bigcodebench_{idx}",
#         "index": int(idx),
#         # Keep BigCodeBench fields so we can build the *native* instruct prompt at eval time.
#         # (The `question` above is LCB-formatted for compatibility with other code tasks.)
#         "starter_code": code_prompt,
#         "instruct_prompt": example.get("instruct_prompt"),
#         "truncated_instruct_prompt": truncated_instruct_prompt,
#         "code_prompt": code_prompt,
#         "entry_point": example["entry_point"],
#         "metadata": {"func_name": example["entry_point"]},
#         "task_id": example["task_id"],
#     }

# # Note: cchoi1/bigcodebench has 1127 tasks, but we only use 899 for training and 200 for testing.

# def prepare_bigcodebench_data(train_size: int = 899, test_size: int = 228):
#     dataset = load_dataset("cchoi1/bigcodebench", split="v0.1.0_hf")
#     train_dataset = dataset.select(range(train_size))
#     test_dataset = dataset.select(range(train_size, train_size + test_size))

#     entire_dataset = dataset.map(
#         preprocess_fn,
#         with_indices=True,
#         writer_batch_size=10,
#         num_proc=16,
#         remove_columns=dataset.column_names,
#     )
#     print(f"[entire_dataset] n={len(entire_dataset)}")
#     train_dataset = train_dataset.map(
#         preprocess_fn,
#         with_indices=True,
#         writer_batch_size=10,
#         num_proc=16,
#         remove_columns=train_dataset.column_names,
#     )
#     print(f"[train_dataset] n={len(train_dataset)}")
#     test_dataset = test_dataset.map(
#         preprocess_fn,
#         with_indices=True,
#         writer_batch_size=10,
#         num_proc=16,
#         remove_columns=test_dataset.column_names,
#     )
#     print(f"[test_dataset] n={len(test_dataset)}")
#     entire_dataset = DatasetRegistry.register_dataset("bigcodebench", entire_dataset, "all")
#     train_dataset = DatasetRegistry.register_dataset("bigcodebench", train_dataset, "train")
#     test_dataset = DatasetRegistry.register_dataset("bigcodebench", test_dataset, "test")

#     return train_dataset, test_dataset


# if __name__ == "__main__":
#     # train_dataset, test_dataset = prepare_bigcodebench_data()
#     # print("Train dataset path:", train_dataset.get_data_path())
#     # print("Test dataset path:", test_dataset.get_data_path())

#     # # Print a sample
#     # print("\nSample train example:")
#     # print(train_dataset[0])
#     # print("\nSample test example:")
#     # print(test_dataset[0])
#     hf_dataset = load_dataset("cchoi1/bigcodebench", split="v0.1.0_hf")
#     task_ids_to_add = [
#         'BigCodeBench/1132', 'BigCodeBench/1116', 'BigCodeBench/1127', 
#         'BigCodeBench/1115', 'BigCodeBench/1120', 'BigCodeBench/1124', 'BigCodeBench/1130', 'BigCodeBench/1134', 
#         'BigCodeBench/1114', 'BigCodeBench/1117', 'BigCodeBench/1121', 'BigCodeBench/1131', 'BigCodeBench/1119', 
#         'BigCodeBench/1135', 'BigCodeBench/1139', 'BigCodeBench/1129', 'BigCodeBench/1128', 'BigCodeBench/1118', 
#         'BigCodeBench/1126', 'BigCodeBench/1112', 'BigCodeBench/1125', 'BigCodeBench/1113', 'BigCodeBench/1138', 
#         'BigCodeBench/1137', 'BigCodeBench/1136', 'BigCodeBench/1123', 'BigCodeBench/1122', 'BigCodeBench/1133'
#     ]
#     for task_id in task_ids_to_add:
#         ex = hf_dataset.filter(lambda ex: ex["task_id"] == task_id)
#         test_dataset.add_item(ex)
#     test_dataset = DatasetRegistry.load_dataset("bigcodebench", "test")
#     # Add these task_ids from cchoi1/bigcodebench/v0.1.0_hf to test_dataset and re-register

import re
from typing import List, Set

from datasets import load_dataset, concatenate_datasets

from rllm.data.dataset import DatasetRegistry
from rllm.data.utils import fetch_live_code_bench_system_prompt


def preprocess_fn(example, idx):
    instruct_prompt = example["instruct_prompt"]
    pattern = r"You should write self-contained code starting with\s*:?\s*"
    truncated_instruct_prompt = re.split(pattern, instruct_prompt, maxsplit=1)[0].rstrip()

    code_prompt = example["code_prompt"]
    question = fetch_live_code_bench_system_prompt(truncated_instruct_prompt, code_prompt)

    reference_solution = "```python\n" + example["code_prompt"] + "\n" + example["canonical_solution"] + "\n```"

    # Prefer stable id based on task_id suffix (BigCodeBench/1132 -> bigcodebench_1132)
    task_id = example.get("task_id")
    suffix = None
    if isinstance(task_id, str) and "/" in task_id:
        suffix = task_id.split("/")[-1]
    if suffix is not None and suffix.isdigit():
        uid = f"bigcodebench_{suffix}"
        index = int(suffix)
    else:
        uid = f"bigcodebench_{idx}"
        index = int(idx)

    return {
        "question": question,
        "reference_solution": reference_solution,
        "ground_truth": example["test"],
        "data_source": "bigcodebench",
        "uid": uid,
        "index": index,
        "starter_code": code_prompt,
        "instruct_prompt": example.get("instruct_prompt"),
        "truncated_instruct_prompt": truncated_instruct_prompt,
        "code_prompt": code_prompt,
        "entry_point": example["entry_point"],
        "metadata": {"func_name": example["entry_point"]},
        "task_id": task_id,
    }


def _get_column_or_iter(ds, col: str) -> List[str]:
    # Works for HF Dataset, and many DatasetRegistry wrappers
    try:
        return [str(x) for x in ds[col]]
    except Exception:
        out = []
        for i in range(len(ds)):
            ex = ds[i]
            out.append(str(ex.get(col, "")))
        return out

from datasets import load_dataset, concatenate_datasets
from datasets import Dataset as HFDataset


def as_hf_dataset(ds):
    """Convert a DatasetRegistry dataset (or wrapper) into a HuggingFace Dataset."""
    if isinstance(ds, HFDataset):
        return ds

    # common wrapper attribute patterns
    inner = getattr(ds, "hf_dataset", None) or getattr(ds, "dataset", None) or getattr(ds, "_dataset", None)
    if isinstance(inner, HFDataset):
        return inner

    # most reliable: reload from the saved parquet path
    if hasattr(ds, "get_data_path"):
        path = ds.get_data_path()
        return load_dataset("parquet", data_files=path, split="train")

    raise TypeError(f"Don't know how to convert object of type {type(ds)} into HF Dataset.")



def add_task_ids_to_bigcodebench_test_only(
    task_ids_to_add: List[str],
    *,
    registry_name: str = "bigcodebench",
    hf_repo_id: str = "cchoi1/bigcodebench",
    hf_split: str = "v0.1.0_hf",
):
    # 1) Load existing preprocessed test split (DO NOT touch train/all)
    test_object = DatasetRegistry.load_dataset(registry_name, "test")
    test_ds = as_hf_dataset(test_object)

    existing_test_task_ids: Set[str] = set(_get_column_or_iter(test_ds, "task_id"))
    wanted = [tid for tid in task_ids_to_add if tid not in existing_test_task_ids]

    print(f"[test] existing n={len(test_ds)}")
    print(f"[add] requested={len(task_ids_to_add)} new={len(wanted)} (skipping already-present)")

    if not wanted:
        print("[add] nothing to add; leaving test unchanged")
        return test_ds

    # 2) Load raw HF dataset and select rows by task_id
    hf_ds = load_dataset(hf_repo_id, split=hf_split)
    hf_task_ids = hf_ds["task_id"]

    wanted_set = set(wanted)
    extra_indices = [i for i, tid in enumerate(hf_task_ids) if tid in wanted_set]

    missing = sorted(wanted_set - set(hf_task_ids))
    if missing:
        print(f"[WARN] {len(missing)} task_ids not found in HF split. Example: {missing[:5]}")

    if not extra_indices:
        print("[add] none of the requested task_ids were found; leaving test unchanged")
        return test_ds

    extra_raw = hf_ds.select(sorted(extra_indices))

    # 3) Preprocess ONLY the extras
    extra_proc = extra_raw.map(
        preprocess_fn,
        with_indices=True,
        writer_batch_size=10,
        num_proc=16,
        remove_columns=extra_raw.column_names,
    )

    # 4) Append to existing test, then de-dupe by task_id
    new_test = concatenate_datasets([test_ds, extra_proc])

    seen = set()
    keep = []
    for i, tid in enumerate(_get_column_or_iter(new_test, "task_id")):
        if tid not in seen:
            seen.add(tid)
            keep.append(i)
    new_test = new_test.select(keep)

    print(f"[test] after append+dedupe n={len(new_test)} (added {len(new_test) - len(test_ds)})")

    # 5) Re-register ONLY the test split
    DatasetRegistry.register_dataset(registry_name, new_test, "test_new")
    print("[registry] re-registered split:", f"{registry_name}/test_new")

    return new_test


if __name__ == "__main__":
    task_ids_to_add = [
        'BigCodeBench/1132', 'BigCodeBench/1116', 'BigCodeBench/1127',
        'BigCodeBench/1115', 'BigCodeBench/1120', 'BigCodeBench/1124', 'BigCodeBench/1130', 'BigCodeBench/1134',
        'BigCodeBench/1114', 'BigCodeBench/1117', 'BigCodeBench/1121', 'BigCodeBench/1131', 'BigCodeBench/1119',
        'BigCodeBench/1135', 'BigCodeBench/1139', 'BigCodeBench/1129', 'BigCodeBench/1128', 'BigCodeBench/1118',
        'BigCodeBench/1126', 'BigCodeBench/1112', 'BigCodeBench/1125', 'BigCodeBench/1113', 'BigCodeBench/1138',
        'BigCodeBench/1137', 'BigCodeBench/1136', 'BigCodeBench/1123', 'BigCodeBench/1122', 'BigCodeBench/1133'
    ]

    new_test = add_task_ids_to_bigcodebench_test_only(task_ids_to_add)
    print("Updated test dataset path:", new_test.get_data_path() if hasattr(new_test, "get_data_path") else "(n/a)")

