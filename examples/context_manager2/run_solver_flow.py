import asyncio
import json
import os
import sys
from copy import deepcopy

from transformers import AutoTokenizer

from solver_flow import SolverWorkflow
from rllm.data.dataset import DatasetRegistry
from rllm.engine import OpenAIEngine
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
from rllm.rewards.reward_fn import code_reward_fn


def load_data(n=1, split="test"):
    """Load code data using the Dataset interface."""
    dataset = DatasetRegistry.load_dataset("lcb", split)
    if dataset is None:
        print(f"Dataset 'lcb' split '{split}' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return []

    data = []
    for idx, example in enumerate(dataset):
        processed = process_task(example, idx)
        for _ in range(n):
            data.append(deepcopy(processed))
    return data


def process_task(example, idx):
    """Process example into the expected format."""
    question = example.get("question", "")
    ground_truth = example.get("ground_truth", example.get("tests", {}))
    data_source = example.get("data_source", "livecodebench")

    task = {
        "question": question,
        "ground_truth": ground_truth,
        "idx": idx,
        "data_source": data_source,
        "metadata": example.get("metadata", {}),
    }
    return task


def evaluate_results(results):
    """Evaluate the results and compute pass@k metrics."""
    from collections import defaultdict

    problem_correct_map = defaultdict(int)
    problem_total_map = defaultdict(int)

    for episode in results:
        problem = episode.task.get("question", "")
        is_correct = episode.is_correct  # set by SolverWorkflow (best-of-N inside workflow)
        problem_correct_map[problem] += int(is_correct)
        problem_total_map[problem] += 1

    k = max(problem_total_map.values()) if problem_total_map else 1
    total_problems = len(problem_correct_map)

    if total_problems > 0:
        pass_at_1 = sum(problem_correct_map.values()) / sum(problem_total_map.values())
        pass_at_k = sum(1 for _, correct in problem_correct_map.items() if correct > 0) / total_problems
    else:
        pass_at_1 = 0.0
        pass_at_k = 0.0

    print("Total unique problems:", total_problems)
    print("Average Pass@1 Accuracy:", pass_at_1)
    print(f"Average Pass@{k} Accuracy:", pass_at_k)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Configuration
    n_parallel_tasks = 128
    n_solutions = 1
    n_turns = 4  # Number of iterative refinement turns
    n_prev_attempts = 1  # Number of previous attempts to include in prompt
    split = "test"  # "train" or "test"

    # model_name = "Qwen/Qwen3-0.6B"
    # model_name = "Qwen/Qwen3-1.7B"
    model_name = "Qwen/Qwen3-4B"
    # model_name = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    rollout_engine = OpenAIEngine(
        model=model_name,
        tokenizer=tokenizer,
        max_prompt_length=4096,
        max_response_length=8192,
        base_url="http://localhost:30000/v1",
        api_key="None",
        sampling_params={"temperature": 0.6, "top_p": 0.95},
    )

    engine = AgentWorkflowEngine(
        workflow_cls=SolverWorkflow,
        workflow_args={
            "n_solutions": n_solutions,
            "n_turns": n_turns,
            "n_prev_attempts": n_prev_attempts,
            "reward_function": code_reward_fn,
            "language": "python",
        },
        rollout_engine=rollout_engine,
        config=None,
        n_parallel_tasks=n_parallel_tasks,
        retry_limit=1,
    )

    # Load tasks
    print(f"Loading {split} dataset...")
    tasks = load_data(n=1, split=split)
    print(f"Loaded {len(tasks)} tasks")

    if not tasks:
        print("No tasks loaded. Exiting.")
        sys.exit(1)

    results = asyncio.run(engine.execute_tasks(tasks))

    # Evaluate results
    print("Evaluating results...")
    evaluate_results(results)

    # Save results
    os.makedirs("logs", exist_ok=True)
    out_path = f"logs/solver_flow_lcb_{split}.json"
    with open(out_path, "w") as f:
        json.dump([episode.to_dict() for episode in results], f, indent=4)

    print(f"\nResults saved to {out_path}")
