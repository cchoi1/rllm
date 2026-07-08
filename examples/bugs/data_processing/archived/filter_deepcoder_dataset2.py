#!/usr/bin/env python3
"""
Filter DeepCoder dataset and create a new HuggingFace dataset with only examples that pass all tests.

This script:
1. Loads "taco" and "primeintellect" datasets from DeepCoder-Preview-Dataset
2. For each example, checks if at least one reference solution passes all unit tests
3. Creates a new HuggingFace dataset with only passing examples
4. Pushes the dataset to HuggingFace with separate subsets for "taco" and "primeintellect"

Usage:
    python filter_deepcoder_dataset2.py \\
        --output_dataset_name username/filtered-deepcoder-dataset \\
        --push_private
"""

import argparse
import json
from typing import Any, Optional, List, Dict
from tqdm import tqdm

from datasets import Dataset, DatasetDict, load_dataset
from rllm.data.utils import fetch_live_code_bench_system_prompt
from rllm.rewards.reward_fn import code_reward_fn


def check_solution_passes_tests(
    solution: str,
    tests: Any,
    data_source: Optional[str],
    example_idx: int,
    dataset_name: str,
) -> bool:
    """Check if a solution passes all unit tests."""
    try:
        # Prepare task_info for code_reward_fn
        task_info = {"data_source": data_source, "ground_truth": tests}
        
        # Evaluate the solution
        if "```python" not in solution:
            solution = "```python\n" + solution + "\n```"
        reward_output = code_reward_fn(task_info=task_info, action=solution)
        if not reward_output.is_correct:
            print(f"  [{dataset_name}] Example {example_idx} failed")
            print(f"  [{dataset_name}] Error message: {reward_output.metadata['test_results'][0]['error_message']}")
        
        return reward_output.is_correct
    except Exception as e:
        # If evaluation fails, consider it as not passing
        if example_idx % 100 == 0:  # Only print occasionally to avoid spam
            print(f"  [{dataset_name}] Warning: Example {example_idx} evaluation failed: {e}")
        return False


def normalize_tests(tests_raw: Any, metadata: Dict) -> List[Dict]:
    """Normalize tests to a standard list format."""
    # Handle different test formats
    if isinstance(tests_raw, str):
        tests = json.loads(tests_raw)
    else:
        tests = tests_raw

    # Convert TACO format to standard format
    if isinstance(tests, dict) and "inputs" in tests and "outputs" in tests:
        normalized_tests = []
        for input_val, output_val in zip(tests["inputs"], tests["outputs"], strict=False):
            normalized_tests.append({"input": input_val, "output": output_val, "testtype": "stdin_stdout"})
        tests = normalized_tests

    # Ensure tests is always a list
    if not isinstance(tests, list):
        tests = [tests] if tests else []

    # Add metadata to each test
    for test in tests:
        if test.get("testtype") == "functional" and metadata.get("func_name") is not None:
            test["metadata"] = {"func_name": str(metadata["func_name"])}
        else:
            test["metadata"] = {"func_name": None}

    return tests


def process_dataset(dataset_name: str, data_source: str, split: str = "train") -> List[Dict]:
    """Process a dataset and return only examples that pass all tests."""
    print(f"\n{'='*80}")
    print(f"Processing {dataset_name} dataset ({data_source})")
    print(f"{'='*80}")
    
    # Load the dataset
    dataset = load_dataset("agentica-org/DeepCoder-Preview-Dataset", name=dataset_name, split=split)
    print(f"Loaded {len(dataset)} examples from {dataset_name}")
    
    passing_examples = []
    total_passed = 0
    total_failed = 0
    
    # Process each example
    for idx, example in enumerate(tqdm(dataset, desc=f"Processing {dataset_name}")):
        starter_code = example.get("starter_code", "")
        question = fetch_live_code_bench_system_prompt(example["problem"], starter_code if starter_code else None)
        
        tests_raw = example["tests"]
        metadata = example.get("metadata", {})
        tests = normalize_tests(tests_raw, metadata)
        
        # Get solutions
        solutions = example.get("solutions", [])
        if not solutions:
            total_failed += 1
            continue
        
        # Check if at least one solution passes all tests
        passing_solution = None
        for solution in solutions:
            if check_solution_passes_tests(solution, tests, data_source, idx, dataset_name):
                passing_solution = solution
                break
        
        if passing_solution is not None:
            # Create the example in the format we want
            processed_example = {
                "problem": example["problem"],
                "question": question,
                "starter_code": starter_code,
                "tests": json.dumps(tests),
                "solutions": [passing_solution],  # Only include the solution that passes
                "metadata": json.dumps(metadata),
                "data_source": data_source,
                "uid": f"{dataset_name}_{idx}",
                "index": idx,
            }
            passing_examples.append(processed_example)
            total_passed += 1
        else:
            total_failed += 1
    
    print(f"\n[{dataset_name}] Summary:")
    print(f"  Total examples: {len(dataset)}")
    print(f"  Passed: {total_passed}")
    print(f"  Failed: {total_failed}")
    print(f"  Pass rate: {total_passed/len(dataset)*100:.2f}%")
    
    return passing_examples


def main():
    parser = argparse.ArgumentParser(description="Filter DeepCoder dataset and push to HuggingFace")
    parser.add_argument(
        "--output_dataset_name",
        type=str,
        required=True,
        help="HuggingFace dataset name (e.g., 'username/filtered-deepcoder-dataset')"
    )
    parser.add_argument(
        "--push_private",
        action="store_true",
        help="Push as a private dataset"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to process (default: train)"
    )
    
    args = parser.parse_args()
    
    # Process both datasets
    
    primeintellect_examples = process_dataset("primeintellect", "primeintellect", split=args.split)
    taco_examples = process_dataset("taco", "taco", split=args.split)
    
    # Create HuggingFace datasets
    print(f"\n{'='*80}")
    print("Creating HuggingFace datasets")
    print(f"{'='*80}")
    
    taco_dataset = Dataset.from_list(taco_examples)
    primeintellect_dataset = Dataset.from_list(primeintellect_examples)
    
    print(f"Created taco dataset: {len(taco_dataset)} examples")
    print(f"Created primeintellect dataset: {len(primeintellect_dataset)} examples")
    
    # Create DatasetDict with subsets
    dataset_dict = DatasetDict({
        "taco": taco_dataset,
        "primeintellect": primeintellect_dataset,
    })
    
    # Push to HuggingFace
    print(f"\n{'='*80}")
    print(f"Pushing to HuggingFace: {args.output_dataset_name}")
    print(f"{'='*80}")
    
    try:
        dataset_dict.push_to_hub(
            repo_id=args.output_dataset_name,
            private=args.push_private,
        )
        print(f"\n✅ Successfully pushed dataset to {args.output_dataset_name}")
        print(f"   - taco subset: {len(taco_dataset)} examples")
        print(f"   - primeintellect subset: {len(primeintellect_dataset)} examples")
        print(f"   - Total examples: {len(taco_dataset) + len(primeintellect_dataset)}")
    except Exception as e:
        print(f"\n❌ Error pushing dataset to HuggingFace: {e}")
        import traceback
        traceback.print_exc()
        print("\nNote: Make sure you are logged in to HuggingFace:")
        print("  huggingface-cli login")
        print("  or set HF_TOKEN environment variable")
        raise


if __name__ == "__main__":
    main()