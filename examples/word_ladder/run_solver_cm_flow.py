import argparse
import asyncio
import json
import os
import sys
from copy import deepcopy

from transformers import AutoTokenizer

from solver_cm_flow import SolverCMWorkflow
from rllm.data.dataset import DatasetRegistry
from rllm.engine import OpenAIEngine
from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
from rllm.rewards.word_ladder_reward import word_ladder_reward_fn, word_ladder_reward_fn_eval

# Make sure word_ladder helpers are importable if needed
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "word_ladder"))


def load_data(n=1):
    """Load word ladder data using the Dataset interface."""
    dataset = DatasetRegistry.load_dataset("word_ladder", "test")
    if dataset is None:
        print("Dataset not found, preparing dataset...")
        from prepare_word_ladder_data import prepare_word_ladder_data

        _, dataset = prepare_word_ladder_data()

    data = []
    for idx, example in enumerate(dataset):
        processed = process_word_ladder_fn(example, idx)
        for _ in range(n):
            data.append(deepcopy(processed))
    return data


def process_word_ladder_fn(example, idx):
    """Process word ladder example into the expected format."""
    question = example["question"]
    answer = example.get("answer") or example.get("ground_truth", "")

    # Extract start and end words from question if possible
    import re
    start_word = None
    end_word = None
    
    # Try to extract from question
    patterns = [
        r"from\s+(\w+)\s+to\s+(\w+)",
        r"(\w+)\s+->\s+(\w+)",
        r"transform\s+(\w+)\s+to\s+(\w+)",
        r"(\w+)\s+to\s+(\w+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, re.IGNORECASE)
        if match:
            start_word = match.group(1)
            end_word = match.group(2)
            break
    
    # If not found, try to extract from answer
    if not start_word or not end_word:
        if isinstance(answer, str):
            words = answer.split()
            if len(words) >= 2:
                start_word = words[0]
                end_word = words[-1]
        elif isinstance(answer, list) and len(answer) >= 2:
            start_word = str(answer[0])
            end_word = str(answer[-1])

    task = {
        "question": question,
        "ground_truth": answer,
        "idx": idx,
        "data_source": "word_ladder",
        "start_word": start_word,
        "end_word": end_word,
    }
    return task


def evaluate_results(results):
    """Evaluate the results and compute pass@k metrics."""
    from collections import defaultdict

    problem_correct_map = defaultdict(int)
    problem_total_map = defaultdict(int)

    for episode in results:
        problem = episode.task["question"]
        is_correct = episode.is_correct  # set by SolverCMWorkflow (best-of-N inside workflow)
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
    parser = argparse.ArgumentParser(description="Run word ladder solver CM evaluation")
    parser.add_argument(
        "--cm-description-only",
        action="store_true",
        help="If set, CM only describes previous attempts; otherwise CM provides guidance",
    )
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Configuration
    n_parallel_tasks = 128
    n_solutions = 1
    n_turns = 4
    n_prev_attempts = 4  # Number of previous attempts to include in prompt
    cm_description_only = args.cm_description_only  # If True, CM only describes previous attempts; if False, CM provides guidance

    # model_name = "Qwen/Qwen3-0.6B"
    # model_name = "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B"
    model_name = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model_name = "o4-mini"

    rollout_engine = OpenAIEngine(
        model=model_name,
        tokenizer=tokenizer,
        max_prompt_length=4096,
        max_response_length=8192,
        base_url="http://localhost:30000/v1",
        api_key="None",
        sampling_params={"temperature": 0.6, "top_p": 0.95},
    )
    # rollout_engine = OpenAIEngine(
    #     model=model_name,
    #     base_url="https://api.openai.com/v1",
    #     api_key=os.getenv("OPENAI_API_KEY"),
    #     sampling_params={
    #         "max_completion_tokens": 32768,
    #     },
    # )

    engine = AgentWorkflowEngine(
        workflow_cls=SolverCMWorkflow,
        workflow_args={
            "n_solutions": n_solutions,
            "n_turns": n_turns,
            "n_prev_attempts": n_prev_attempts,
            "cm_description_only": cm_description_only,  # CM mode: description only vs guidance
            "reward_function": word_ladder_reward_fn_eval,
        },
        rollout_engine=rollout_engine,
        config=None,
        n_parallel_tasks=n_parallel_tasks,
        retry_limit=1,
    )

    # Load word ladder tasks
    tasks = load_data(n=1)
    tasks = tasks[:300]
    print(f"Loaded {len(tasks)} word ladder tasks")

    results = asyncio.run(engine.execute_tasks(tasks))

    # Evaluate results
    print("Evaluating results...")
    evaluate_results(results)

    # Save results
    os.makedirs("logs", exist_ok=True)
    out_path = "logs/solver_cm_word_ladder.json"
    with open(out_path, "w") as f:
        json.dump([episode.to_dict() for episode in results], f, indent=4)

    print(f"\nResults saved to {out_path}")

