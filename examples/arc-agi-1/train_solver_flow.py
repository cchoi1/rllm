import asyncio
import multiprocessing as mp
try: 
    mp.set_start_method("spawn", force=True)
except RuntimeError: 
    pass
asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

import hydra
import os
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
os.environ["VLLM_ENGINE_ITERATION_TIMEOUT_S"] = "1000000000"

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer
# Import solver_flow from the same directory
# Note: Using importlib because directory name has hyphens which Python can't handle in normal imports
import importlib.util
spec = importlib.util.spec_from_file_location(
    "solver_flow",
    os.path.join(os.path.dirname(__file__), "solver_flow.py")
)
solver_flow_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver_flow_module)
SolverWorkflow = solver_flow_module.SolverWorkflow
from rllm.rewards.reward_types import RewardOutput
from rllm import Action
import re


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
        eval: If True, use strict evaluation (exact match only). For training, use False to allow partial credit.
    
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
        # For training (eval=False), allow partial credit (score >= 0.9)
        # For evaluation (eval=True), require exact match (score == 1.0)
        is_correct = (score >= 0.9) if not eval else (score == 1.0)
        
        validation = "correct_solution" if is_correct else ("partial_solution" if score > 0.0 else "incorrect_solution")
        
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


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    train_dataset = DatasetRegistry.load_dataset("arc-agi-1", "train")
    if train_dataset is None:
        print("Train dataset 'arc-agi-1' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return
    
    test_dataset = DatasetRegistry.load_dataset("arc-agi-1", "test")
    if test_dataset is None:
        print("Test dataset 'arc-agi-1' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return

    trainer = AgentTrainer(
        workflow_class=SolverWorkflow,
        workflow_args={
            "n_solutions": 1,
            "n_turns": 4,  # Number of turns with feedback refinement
            "n_prev_attempts": 4,  # Number of previous attempts to include in prompt
            "reward_function": arc_agi_1_reward_fn,  # Use default eval=False for training (partial credit)
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()