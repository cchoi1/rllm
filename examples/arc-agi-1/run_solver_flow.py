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
from rllm.rewards.reward_types import RewardOutput
from rllm import Action
import re

# Make sure arc-agi-1 helpers are importable if needed
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "arc-agi-1"))


def extract_solution(solution_str: str) -> str | None:
    """Extract the solution from the solution string."""
    # Remove everything before the first "Assistant:" if present
    if "Assistant:" in solution_str:
        solution_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        solution_str = solution_str.split("<|im_start|>assistant", 1)[1]

    # Look for answer pattern in the entire string
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.IGNORECASE | re.DOTALL)
    matches = list(match)
    if matches:
        final_answer = matches[-1].group(1).strip()
        return final_answer
    
    # If no answer tags, return the stripped string
    return solution_str.strip() if solution_str.strip() else None


def arc_agi_1_reward_fn(task_info: dict, action: str | Action, eval: bool = False) -> RewardOutput:
    """
    A specialized reward function for arc-agi-1 tasks.
    
    Evaluates whether the agent correctly solves the ARC-AGI-1 task.
    Uses reasoning_gym's scoring if available, otherwise falls back to exact match.
    
    Args:
        task_info: Dictionary containing question, ground_truth, metadata
        action: The agent's solution string
        eval: If True, use strict evaluation (exact match only)
    
    Returns:
        RewardOutput with reward and metadata
    """
    try:
        if isinstance(action, Action):
            action = action.action
        
        # Extract solution from action (may contain <answer> tags)
        extracted = extract_solution(action)
        if extracted is None:
            return RewardOutput(
                reward=0.0,
                is_correct=False,
                metadata={
                    "validation": "invalid_solution",
                    "error": "No solution extracted from answer tags",
                }
            )
        
        # Get ground truth
        ground_truth = task_info.get("ground_truth") or task_info.get("answer", "")
        if not ground_truth:
            return RewardOutput(
                reward=0.0,
                is_correct=False,
                metadata={
                    "validation": "invalid_solution",
                    "error": "No ground truth provided",
                }
            )
        
        # Try to use reasoning_gym's scoring if available
        try:
            import reasoning_gym
            
            # Get metadata
            metadata = task_info.get("metadata", {})
            entry = {
                "question": task_info.get("question", ""),
                "answer": ground_truth,
                "metadata": metadata,
            }
            
            # Try to use reasoning_gym's score_answer function
            if hasattr(reasoning_gym, "score_answer"):
                score = reasoning_gym.score_answer(extracted, entry)
            else:
                # Fall back to exact match
                score = 1.0 if extracted.strip() == str(ground_truth).strip() else 0.0
        except (ImportError, AttributeError):
            # Fall back to exact match if reasoning_gym is not available
            score = 1.0 if extracted.strip() == str(ground_truth).strip() else 0.0
        
        # Determine correctness
        is_correct = (score >= 1.0) if not eval else (score == 1.0)
        
        validation = "correct_solution" if is_correct else "incorrect_solution"
        
        return RewardOutput(
            reward=score,
            is_correct=is_correct,
            metadata={
                "validation": validation,
                "score": score,
                "extracted_solution": extracted[:200],  # Truncate for logging
            }
        )
    
    except Exception as e:
        return RewardOutput(
            reward=0.0,
            is_correct=False,
            metadata={
                "validation": "invalid_solution",
                "error": str(e),
            }
        )


def arc_agi_1_reward_fn_eval(task_info: dict, action):
    """Wrapper for arc_agi_1_reward_fn with eval=True."""
    return arc_agi_1_reward_fn(task_info, action, eval=True)


def extract_solution(solution_str: str) -> str | None:
    """Extract the solution from the solution string."""
    # Remove everything before the first "Assistant:" if present
    if "Assistant:" in solution_str:
        solution_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        solution_str = solution_str.split("<|im_start|>assistant", 1)[1]

    # Look for answer pattern in the entire string
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.IGNORECASE | re.DOTALL)
    matches = list(match)
    if matches:
        final_answer = matches[-1].group(1).strip()
        return final_answer
    
    # If no answer tags, return the stripped string
    return solution_str.strip() if solution_str.strip() else None


def load_data(n=1):
    """Load arc-agi-1 data using the Dataset interface."""
    dataset = DatasetRegistry.load_dataset("arc-agi-1", "test")
    if dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_data import prepare_arc_agi_1_data

        _, dataset = prepare_arc_agi_1_data()

    data = []
    for idx, example in enumerate(dataset):
        processed = process_arc_agi_1_fn(example, idx)
        for _ in range(n):
            data.append(deepcopy(processed))
    return data


def process_arc_agi_1_fn(example, idx):
    """Process arc-agi-1 example into the expected format."""
    question = example["question"]
    answer = example.get("answer") or example.get("ground_truth", "")

    task = {
        "question": question,
        "ground_truth": answer,
        "idx": idx,
        "data_source": "arc-agi-1",
        "metadata": example.get("metadata", {}),
    }
    return task


def evaluate_results(results):
    """Evaluate the results and compute pass@k metrics."""
    from collections import defaultdict

    problem_correct_map = defaultdict(int)
    problem_total_map = defaultdict(int)

    for episode in results:
        problem = episode.task["question"]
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
            "reward_function": arc_agi_1_reward_fn_eval,
        },
        rollout_engine=rollout_engine,
        config=None,
        n_parallel_tasks=n_parallel_tasks,
        retry_limit=1,
    )

    # Load arc-agi-1 tasks
    print("Loading arc-agi-1 dataset...")
    tasks = load_data(n=1)
    print(f"Loaded {len(tasks)} arc-agi-1 tasks")

    results = asyncio.run(engine.execute_tasks(tasks))

    # Evaluate results
    print("Evaluating results...")
    evaluate_results(results)

    # Save results
    os.makedirs("logs", exist_ok=True)
    out_path = "logs/solver_arc_agi_1.json"
    with open(out_path, "w") as f:
        json.dump([episode.to_dict() for episode in results], f, indent=4)

    print(f"\nResults saved to {out_path}")
