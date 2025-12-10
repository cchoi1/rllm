import argparse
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
from rllm.rewards.arc_agi_1_reward import arc_agi_1_reward_fn
from rllm.trainer.agent_trainer import AgentTrainer
# Import solver_cm_flow from the same directory
# Note: Using importlib because directory name has hyphens which Python can't handle in normal imports
import importlib.util
spec = importlib.util.spec_from_file_location(
    "solver_cm_flow",
    os.path.join(os.path.dirname(__file__), "solver_cm_flow.py")
)
solver_cm_flow_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver_cm_flow_module)
ArcAgi1CMWorkflow = solver_cm_flow_module.ArcAgi1CMWorkflow
ArcAgi1Result = solver_cm_flow_module.ArcAgi1Result
format_feedback = solver_cm_flow_module.format_feedback


def create_verifier():
    """Create a verifier function that wraps arc_agi_1_reward_fn and returns ArcAgi1Result."""
    def verifier(task: dict, solution: str) -> ArcAgi1Result:
        # arc_agi_1_reward_fn will extract solution from <answer> tags itself
        # so we pass the full model response (which may contain answer tags)
        # Use arc_agi_1_reward_fn with eval=False for training (allows partial credit)
        task_info = {
            "data_source": task.get("data_source", "arc-agi-1"),
            "ground_truth": task.get("ground_truth"),
            "question": task.get("question") or task.get("problem") or task.get("prompt"),
            "metadata": task.get("metadata", {}),  # Pass metadata if available
        }
        
        reward_output = arc_agi_1_reward_fn(task_info, solution, eval=False)
        metadata = reward_output.metadata
        
        # Format feedback using format_feedback
        feedback = format_feedback(metadata)
        
        return ArcAgi1Result(
            is_correct=reward_output.is_correct,
            feedback=feedback,
            metadata=metadata,
        )
    
    return verifier


def parse_args():
    """Parse command-line arguments before Hydra processes them."""
    parser = argparse.ArgumentParser(add_help=False)  # Don't add help to avoid conflict with Hydra
    parser.add_argument(
        "--cm-description-only",
        action="store_true",
        help="If set, CM only describes previous attempts; otherwise CM provides guidance",
    )
    args, unknown = parser.parse_known_args()
    return args, unknown


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    # Parse custom arguments before Hydra processes them
    custom_args, _ = parse_args()
    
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

    # Create verifier function
    verifier = create_verifier()

    trainer = AgentTrainer(
        workflow_class=ArcAgi1CMWorkflow,
        workflow_args={
            "verifier": verifier,
            "n_turns": 4,  # Number of turns with feedback refinement
            "exclude_truncated": True,  # Exclude truncated responses from prompts
            "n_prev_attempts": 1,  # Number of previous attempts to include in CM prompt
            "cm_description_only": custom_args.cm_description_only,  # If True, CM only describes previous attempts; if False, CM provides guidance
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()