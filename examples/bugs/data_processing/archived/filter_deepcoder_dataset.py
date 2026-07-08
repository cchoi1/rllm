#!/usr/bin/env python3
"""
Filter DeepCoder chunked dataset and save excluded row indexes to a JSON file.

This script:
1. Registers the chunked DeepCoder dataset using DatasetRegistry
2. For each example, checks if at least one reference solution passes all unit tests
3. Saves excluded row indexes to a JSON file (instead of creating a filtered dataset)
4. Optionally creates filtered datasets and pushes them to HuggingFace

Note: The dataset must contain reference solutions. Solutions can be in:
    - example["solutions"] (list of strings)
    - example["extra_info"]["solutions"] (list of strings or JSON string)

Usage:
    # Generate exclusion list
    python filter_deepcoder_dataset.py \\
        --splits train \\
        --output_file excluded_indexes.json
    
    # Filter and push to HuggingFace
    python filter_deepcoder_dataset.py \\
        --splits train \\
        --output_file excluded_indexes.json \\
        --push_to_hub username/filtered-dataset \\
        --push_private
    
The output JSON file has the format:
    {
        "dataset_name": "...",
        "splits": ["train"],
        "excluded_indexes": {
            "dataset_name": {
                "split_name": [0, 5, 10, ...]  // sorted list of excluded indexes
            }
        },
        "statistics": {...}
    }
"""

import argparse
import json
import os
from typing import Dict, Any, List, Optional
from tqdm import tqdm

from datasets import Dataset, DatasetDict
from rllm.rewards.reward_fn import code_reward_fn
from rllm.data.dataset import DatasetRegistry


def register_deepcoder_chunked_dataset():
    """Register the chunked DeepCoder dataset for training."""
    deepcoder_chunks_dir = "/nlp/scr/cchoi1/rllm/rllm/data/datasets/deepcoder_verl_chunks"
    if not os.path.exists(deepcoder_chunks_dir):
        print(f"DeepCoder chunks directory not found: {deepcoder_chunks_dir}")
        print("Please run prepare_deepcoder_data.py first to generate the chunks.")
        return None, None
    print(f"Registering chunked DeepCoder dataset from: {deepcoder_chunks_dir}")
    
    train_dataset = DatasetRegistry.register_chunked_dataset(
        name="deepcoder_chunked",
        chunks_dir=deepcoder_chunks_dir,
        split="train"
    )
    
    test_dataset = DatasetRegistry.register_chunked_dataset(
        name="deepcoder_chunked",
        chunks_dir=deepcoder_chunks_dir,
        split="test"
    )
    
    print(f"Registered chunked dataset: {train_dataset.name}")
    print(f"Available splits: {DatasetRegistry.get_dataset_splits('deepcoder_chunked')}")
    
    return train_dataset, test_dataset


def extract_solutions(example: Dict[str, Any]) -> Optional[List[str]]:
    """Extract solutions from an example in various possible formats."""
    # Try different possible locations for solutions
    solutions = None
    
    # Check if solutions are directly in the example
    if "solutions" in example:
        solutions = example["solutions"]
    # Check if solutions are in extra_info
    elif "extra_info" in example:
        extra_info = example["extra_info"]
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except (json.JSONDecodeError, TypeError):
                extra_info = {}
        if isinstance(extra_info, dict) and "solutions" in extra_info:
            solutions = extra_info["solutions"]
    
    # Normalize solutions to a list
    if solutions is None:
        return None
    
    if isinstance(solutions, str):
        try:
            solutions = json.loads(solutions)
        except (json.JSONDecodeError, TypeError):
            # If it's not JSON, treat as a single solution
            solutions = [solutions]
    
    if not isinstance(solutions, list):
        return None
    
    # Filter out non-string solutions
    solutions = [s for s in solutions if isinstance(s, str) and len(s.strip()) > 0]
    
    return solutions if len(solutions) > 0 else None


def extract_tests(example: Dict[str, Any]) -> Optional[Any]:
    """Extract tests from an example."""
    tests = None
    
    # Check if tests are directly in the example
    if "tests" in example:
        tests = example["tests"]
    # Check if tests are in extra_info
    elif "extra_info" in example:
        extra_info = example["extra_info"]
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except (json.JSONDecodeError, TypeError):
                extra_info = {}
        if isinstance(extra_info, dict) and "tests" in extra_info:
            tests = extra_info["tests"]
    
    if tests is None:
        return None
    
    # Parse if it's a JSON string
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except (json.JSONDecodeError, TypeError):
            return None
    
    return tests


def extract_data_source(example: Dict[str, Any]) -> Optional[str]:
    """Extract data_source from an example."""
    # Check various possible locations
    if "data_source" in example:
        return example["data_source"]
    
    if "extra_info" in example:
        extra_info = example["extra_info"]
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except (json.JSONDecodeError, TypeError):
                return None
        if isinstance(extra_info, dict) and "data_source" in extra_info:
            return extra_info["data_source"]
    
    # Try to infer from dataset name or other fields
    return None


def check_solution_passes_tests(
    solution: str,
    tests: Any,
    data_source: Optional[str],
    example_idx: int,
    sol_idx: int,
) -> bool:
    """Check if a solution passes all unit tests."""
    try:
        # Prepare task_info for code_reward_fn
        task_info = {
            "data_source": data_source or "livecodebench",  # Default fallback
            "ground_truth": tests,
        }
        
        # Add code block markers if not present
        if not solution.startswith("```python"):
            solution_with_markers = "```python\n" + solution + "\n```"
        else:
            solution_with_markers = solution
        
        # Evaluate the solution
        reward_output = code_reward_fn(task_info=task_info, action=solution_with_markers)

        if data_source != "livecodebench":
            print(data_source)

        if not reward_output.is_correct:
            print(f"  Warning: Example {example_idx}, solution {sol_idx} did not pass all tests")
            print(f"  Solution: {solution_with_markers}")
            print(f"Error message: {reward_output.metadata.get('error_message', 'No error message')}")
            breakpoint()
        else:
            print(f"  Example {example_idx}, solution {sol_idx} passed all tests")
        
        return reward_output.is_correct
    except Exception as e:
        # If evaluation fails, consider it as not passing
        print(f"  Warning: Example {example_idx}, solution {sol_idx} evaluation failed: {e}")
        return False


def filter_dataset(
    dataset: Dataset,
    dataset_name: str,
    split_name: str,
    num_proc: int = 1,
    batch_size: int = 100,
    verbose: bool = False,
) -> tuple[set[int], dict]:
    """
    Filter a dataset and return excluded indexes.
    
    Returns:
        tuple: (excluded_indexes_set, statistics_dict)
    """
    print(f"\nFiltering {dataset_name}/{split_name} dataset ({len(dataset)} examples)...")
    
    # Track excluded indexes and reasons
    excluded_indexes = set()
    skipped_no_solutions = 0
    skipped_no_tests = 0
    skipped_no_valid_solution = 0
    
    for idx in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):
        example = dataset[idx]
        
        # Check if example has solutions
        solutions = extract_solutions(example)
        if solutions is None or len(solutions) == 0:
            skipped_no_solutions += 1
            excluded_indexes.add(idx)
            if verbose:
                print(f"Example {idx}: No solutions found, excluding")
            continue
        
        # Check if example has tests
        tests = extract_tests(example)
        if tests is None:
            skipped_no_tests += 1
            excluded_indexes.add(idx)
            if verbose:
                print(f"Example {idx}: No tests found, excluding")
            continue
        
        # Check if at least one solution passes
        data_source = extract_data_source(example)
        has_valid_solution = False
        
        for sol_idx, solution in enumerate(solutions):
            if not isinstance(solution, str):
                continue
            
            if check_solution_passes_tests(solution, tests, data_source, idx, sol_idx):
                has_valid_solution = True
                break
        
        if not has_valid_solution:
            skipped_no_valid_solution += 1
            excluded_indexes.add(idx)
            if verbose:
                print(f"Example {idx}: None of {len(solutions)} solutions pass all tests, excluding")
    
    total_excluded = len(excluded_indexes)
    total_included = len(dataset) - total_excluded
    
    print(f"\nFiltering complete:")
    print(f"  Original examples: {len(dataset)}")
    print(f"  Included examples: {total_included}")
    print(f"  Excluded examples: {total_excluded}")
    print(f"    - No solutions: {skipped_no_solutions}")
    print(f"    - No tests: {skipped_no_tests}")
    print(f"    - No valid solution: {skipped_no_valid_solution}")
    if len(dataset) > 0:
        print(f"  Retention rate: {100 * total_included / len(dataset):.1f}%")
    
    # Warn if too many examples are being filtered
    if skipped_no_solutions > len(dataset) * 0.5:
        print(f"\n⚠️  Warning: {skipped_no_solutions} examples ({100*skipped_no_solutions/len(dataset):.1f}%) have no solutions!")
        print("   The dataset may not contain reference solutions. Make sure solutions are present.")
    
    statistics = {
        "total_examples": len(dataset),
        "included_examples": total_included,
        "excluded_examples": total_excluded,
        "skipped_no_solutions": skipped_no_solutions,
        "skipped_no_tests": skipped_no_tests,
        "skipped_no_valid_solution": skipped_no_valid_solution,
        "retention_rate": 100 * total_included / len(dataset) if len(dataset) > 0 else 0.0,
    }
    
    return excluded_indexes, statistics


def main():
    parser = argparse.ArgumentParser(
        description="Filter DeepCoder dataset to remove examples without valid solutions"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="deepcoder_chunked",
        help="Dataset name (default: deepcoder_chunked). Currently only supports deepcoder_chunked.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train"],
        help="Dataset splits to process (default: ['train'])",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="excluded_indexes.json",
        help="Output JSON file path for excluded indexes (default: excluded_indexes.json)",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=1,
        help="Number of processes for parallel processing (default: 1)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed information about each filtered example",
    )
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default=None,
        help="HuggingFace repository name to push filtered dataset to (e.g., 'username/dataset-name'). "
             "If provided, creates filtered datasets and pushes them to HuggingFace.",
    )
    parser.add_argument(
        "--push_private",
        action="store_true",
        help="Make the pushed dataset private (only works if --push_to_hub is provided)",
    )
    
    args = parser.parse_args()
    
    print(f"Loading dataset: {args.dataset_name}")
    print(f"Output file: {args.output_file}")
    
    # Register chunked dataset
    train_dataset, test_dataset = register_deepcoder_chunked_dataset()
    
    if train_dataset is None or test_dataset is None:
        print("Failed to register chunked dataset. Exiting.")
        return
    
    # Convert registered datasets to DatasetDict
    dataset_dict = {}
    for split in args.splits:
        if split == "train":
            data_list = train_dataset.get_data()
            dataset_dict[split] = Dataset.from_list(data_list)
        elif split == "test":
            data_list = test_dataset.get_data()
            dataset_dict[split] = Dataset.from_list(data_list)
        else:
            print(f"Warning: Unknown split '{split}'. Available splits: train, test")
            continue
    
    # Collect excluded indexes for all splits
    excluded_indexes_dict = {}
    all_statistics = {}
    
    # Process each split
    excluded_indexes_dict[args.dataset_name] = {}
    all_statistics[args.dataset_name] = {}
    
    for split_name in args.splits:
        if split_name in dataset_dict:
            excluded_indexes, stats = filter_dataset(
                dataset_dict[split_name],
                args.dataset_name,
                split_name,
                args.num_proc,
                verbose=args.verbose,
            )
            excluded_indexes_dict[args.dataset_name][split_name] = sorted(list(excluded_indexes))
            all_statistics[args.dataset_name][split_name] = stats
        else:
            print(f"Warning: Split '{split_name}' not found in dataset. Available splits: {list(dataset_dict.keys())}")
    
    # Prepare output data
    output_data = {
        "dataset_name": args.dataset_name,
        "splits": args.splits,
        "excluded_indexes": excluded_indexes_dict,
        "statistics": all_statistics,
    }
    
    # Save to JSON file
    print(f"\nSaving excluded indexes to {args.output_file}...")
    os.makedirs(os.path.dirname(args.output_file) if os.path.dirname(args.output_file) else ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    
    # Create filtered datasets and push to HuggingFace if requested
    if args.push_to_hub:
        print(f"\n{'='*80}")
        print(f"Creating filtered datasets and pushing to HuggingFace: {args.push_to_hub}")
        print(f"{'='*80}")
        
        # Create filtered datasets
        filtered_splits = {}
        for split_name in args.splits:
            if split_name in dataset_dict and args.dataset_name in excluded_indexes_dict and split_name in excluded_indexes_dict[args.dataset_name]:
                excluded_set = set(excluded_indexes_dict[args.dataset_name][split_name])
                included_indexes = [i for i in range(len(dataset_dict[split_name])) if i not in excluded_set]
                filtered_splits[split_name] = dataset_dict[split_name].select(included_indexes)
                print(f"  Created filtered {split_name}: {len(included_indexes)} examples (from {len(dataset_dict[split_name])})")
        
        # Push to HuggingFace
        if filtered_splits:
            filtered_dataset = DatasetDict(filtered_splits)
            print(f"\nPushing to HuggingFace: {args.push_to_hub}")
            filtered_dataset.push_to_hub(
                repo_id=args.push_to_hub,
                private=args.push_private,
            )
            print(f"✅ Successfully pushed to {args.push_to_hub}")
        else:
            print("⚠️  Warning: No filtered datasets were created. Skipping HuggingFace push.")
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    total_excluded = sum(
        len(indexes)
        for subset_data in excluded_indexes_dict.values()
        for indexes in subset_data.values()
    )
    print(f"Total excluded indexes across all splits: {total_excluded}")
    print(f"Excluded indexes saved to: {args.output_file}")
    print("="*80)
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()

