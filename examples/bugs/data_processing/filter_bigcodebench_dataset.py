#!/usr/bin/env python3
"""
Filter BigCodeBench dataset and save excluded row indexes to a JSON file.

This script:
1. Loads the BigCodeBench dataset from Hugging Face
2. For each example, checks if at least one reference solution passes all unit tests using bigcodebench_exec.untrusted_check
3. Saves excluded row indexes to a JSON file
4. Creates a filtered dataset without excluded examples
5. Optionally pushes the filtered dataset to Hugging Face Hub

Note: The dataset must contain reference solutions in the canonical_solution field.
The BigCodeBench dataset should have:
    - example["instruct_prompt"] - instruction prompt
    - example["canonical_solution"] - reference solution code
    - example["test"] - test code
    - example["entry_point"] - function entry point name

Usage:
    # Generate exclusion list and push filtered dataset
    python filter_bigcodebench_dataset.py \\
        --dataset_name bigcode/bigcodebench \\
        --split_name v0.1.0_hf \\
        --output_file excluded_indexes.json \\
        --output_dataset_name username/bigcodebench-filtered \\
        --push_to_hub
    
The output JSON file has the format:
    {
        "dataset_name": "bigcode/bigcodebench",
        "subset": "bigcodebench",
        "splits": ["train", "test"],
        "excluded_indexes": {
            "bigcodebench": {
                "train": [0, 5, 10, ...],  // sorted list of excluded indexes
                "test": [2, 7, 15, ...]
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

from datasets import load_dataset

try:
    from rllm.rewards.code_utils.bigcodebench import untrusted_check
except ImportError:
    print("Error: bigcodebench_exec module not found")
    raise


def check_solution_passes_tests(
    code_prompt: str,
    solution: str,
    test_code: str,
    entry_point: Optional[str],
    example_idx: int,
) -> bool:
    """Check if a solution passes all unit tests using bigcodebench.eval.untrusted_check."""
    try:
        code = code_prompt + "\n" + solution
        # Use untrusted_check to validate the solution
        result, metadata = untrusted_check(
            code=code,
            test_code=test_code,
            entry_point=entry_point,
            max_as_limit=300 * 1024,
            max_data_limit=300 * 1024,
            max_stack_limit=300 * 1024,
            min_time_limit=5,
            gt_time_limit=5
        )
        return result == "pass"
            
    except Exception as e:
        # If evaluation fails, consider it as not passing
        print(f"  Warning: Example {example_idx}, solution evaluation failed: {e}")
        return False


def filter_dataset(
    dataset,
    dataset_name: str,
    split_name: str,
    verbose: bool = False,
) -> tuple[set[int], dict, list]:
    """
    Filter a dataset and return excluded indexes, statistics, and included dataset.
    
    Returns:
        tuple: (excluded_indexes_set, statistics_dict, included_dataset)
    """
    print(f"\nFiltering {dataset_name}/{split_name} dataset ({len(dataset)} examples)...")
    
    # Track excluded indexes and reasons
    excluded_indexes = set()
    skipped_no_solutions = 0
    skipped_no_tests = 0
    skipped_no_entry_point = 0
    skipped_no_valid_solution = 0
    
    for idx in tqdm(range(len(dataset)), desc=f"Processing {split_name}"):
        example = dataset[idx]
        
        # Check if example has required fields
        # Check for instruct_prompt (for reference, though not used in validation)
        if "instruct_prompt" not in example:
            if verbose:
                print(f"Example {idx}: No instruct_prompt found (warning only)")
        
        code_prompt = example["code_prompt"]
        solution = example["canonical_solution"]
        test_code = example["test"]
        entry_point = example["entry_point"]
        
        # Check that the solution passes all tests
        if not check_solution_passes_tests(code_prompt, solution, test_code, entry_point, idx):
            excluded_indexes.add(idx)
            if verbose:
                print(f"Example {idx}: Solution does not pass all tests, excluding")
    
    total_excluded = len(excluded_indexes)
    total_included = len(dataset) - total_excluded
    
    print(f"\nFiltering complete:")
    print(f"  Original examples: {len(dataset)}")
    print(f"  Included examples: {total_included}")
    print(f"  Excluded examples: {total_excluded}")
    print(f"    - No canonical_solution: {skipped_no_solutions}")
    print(f"    - No test: {skipped_no_tests}")
    print(f"    - No entry_point: {skipped_no_entry_point}")
    print(f"    - No valid solution: {skipped_no_valid_solution}")
    if len(dataset) > 0:
        print(f"  Retention rate: {100 * total_included / len(dataset):.1f}%")
    
    # Warn if too many examples are being filtered
    if skipped_no_solutions > len(dataset) * 0.5:
        print(f"\n⚠️  Warning: {skipped_no_solutions} examples ({100*skipped_no_solutions/len(dataset):.1f}%) have no canonical_solution!")
        print("   The dataset may not contain reference solutions. Make sure canonical_solution is present.")
    
    statistics = {
        "total_examples": len(dataset),
        "included_examples": total_included,
        "excluded_examples": total_excluded,
        "skipped_no_solutions": skipped_no_solutions,
        "skipped_no_tests": skipped_no_tests,
        "skipped_no_entry_point": skipped_no_entry_point,
        "skipped_no_valid_solution": skipped_no_valid_solution,
        "retention_rate": 100 * total_included / len(dataset) if len(dataset) > 0 else 0.0,
    }
    
    # Create filtered dataset with only included examples
    included_indexes = sorted(set(range(len(dataset))) - excluded_indexes)
    included_dataset = dataset.select(included_indexes)
    
    return excluded_indexes, statistics, included_dataset


def main():
    parser = argparse.ArgumentParser(description="Filter BigCodeBench dataset to remove examples without valid solutions")
    parser.add_argument("--dataset_name", type=str, default="bigcode/bigcodebench", help="Hugging Face dataset name (default: bigcode/bigcodebench)")
    parser.add_argument("--split_name", type=str, default="v0.1.0_hf", help="Dataset split name (default: v0.1.0_hf)")
    parser.add_argument("--output_file", type=str, default="excluded_indexes.json", help="Output JSON file path for excluded indexes (default: excluded_indexes.json)")
    parser.add_argument("--output_dataset_name", type=str, default=None, help="Hugging Face dataset name to push filtered dataset to (e.g., 'username/bigcodebench-filtered'). If not provided, dataset will not be pushed.")
    parser.add_argument("--push_to_hub", action="store_true", help="Push filtered dataset to Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Make the pushed dataset private (default: public)")
    parser.add_argument("--verbose", action="store_true", help="Print detailed information about each filtered example")
    
    args = parser.parse_args()
    
    print(f"Loading dataset: {args.dataset_name}")
    print(f"Split name: {args.split_name}")
    print(f"Output file: {args.output_file}")
    
    # Load dataset from Hugging Face
    try:
        full_dataset = load_dataset(args.dataset_name, split=args.split_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"Loaded {len(full_dataset)} examples from {args.dataset_name}")
    
    # Process entire dataset
    print(f"\nProcessing entire dataset...")
    excluded_indexes, statistics, filtered_dataset = filter_dataset(
        full_dataset,
        args.dataset_name,
        args.split_name,
        verbose=args.verbose,
    )
    
    # Prepare excluded indexes dict (using split_name as the key)
    excluded_indexes_dict = {
        "bigcodebench": {
            args.split_name: sorted(list(excluded_indexes))
        }
    }
    all_statistics = {
        "bigcodebench": {
            args.split_name: statistics
        }
    }
    
    # Prepare output data
    output_data = {
        "dataset_name": args.dataset_name,
        "subset": "bigcodebench",
        "split_name": args.split_name,
        "excluded_indexes": excluded_indexes_dict,
        "statistics": all_statistics,
    }
    
    # Save to JSON file
    print(f"\nSaving excluded indexes to {args.output_file}...")
    os.makedirs(os.path.dirname(args.output_file) if os.path.dirname(args.output_file) else ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    
    # Push filtered dataset to Hugging Face if requested
    if args.push_to_hub or args.output_dataset_name:
        if not args.output_dataset_name:
            print("\n⚠️  Warning: --push_to_hub specified but --output_dataset_name not provided. Skipping push.")
        elif filtered_dataset is None or len(filtered_dataset) == 0:
            print("\n⚠️  Warning: No filtered dataset to push.")
        else:
            print(f"\n📤 Pushing filtered dataset to Hugging Face: {args.output_dataset_name}")
            try:
                # Push the filtered dataset to Hugging Face Hub
                # Create a DatasetDict with the split name to push properly
                from datasets import DatasetDict
                dataset_dict = DatasetDict({args.split_name: filtered_dataset})
                dataset_dict.push_to_hub(
                    repo_id=args.output_dataset_name,
                    private=args.private,
                )
                print(f"✅ Successfully pushed filtered dataset to {args.output_dataset_name}")
                print(f"   Examples: {len(filtered_dataset)}")
                print(f"   Split: {args.split_name}")
            except Exception as e:
                print(f"❌ Error pushing dataset to Hugging Face: {e}")
                import traceback
                traceback.print_exc()
                print("\nNote: Make sure you are logged in to Hugging Face:")
                print("  huggingface-cli login")
                print("  or set HF_TOKEN environment variable")
    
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
    if args.output_dataset_name and (args.push_to_hub or args.output_dataset_name):
        print(f"Filtered dataset pushed to: {args.output_dataset_name}")
    print("="*80)
    
    print("\n✅ Done!")


if __name__ == "__main__":
    main()
