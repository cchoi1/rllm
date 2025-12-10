import argparse
import asyncio
import multiprocessing as mp
import sys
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
from rllm.rewards.word_ladder_reward import word_ladder_reward_fn
from rllm.trainer.agent_trainer import AgentTrainer
from examples.word_ladder.solver_cm_flow import SolverCMWorkflow


# Hardcoded system prompts for each role
SOLVER_SYSTEM_PROMPT = "You are an expert word ladder solver. Think step by step and ensure each word transformation changes exactly one letter."
CM_SYSTEM_PROMPT = "You are a ContextManager that provides clear, actionable feedback to help the solver improve their word ladder solutions."

# Parse custom arguments before Hydra processes them
# Remove custom args from sys.argv so Hydra doesn't see them
_cm_description_only = False
_freeze_cm = False
_use_role_advnorm = False

# Parse boolean flags
if "--cm-description-only" in sys.argv:
    _cm_description_only = True
    sys.argv.remove("--cm-description-only")

if "--freeze-cm" in sys.argv:
    _freeze_cm = True
    sys.argv.remove("--freeze-cm")

if "--use-role-advnorm" in sys.argv:
    _use_role_advnorm = True
    sys.argv.remove("--use-role-advnorm")

@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    
    train_dataset = DatasetRegistry.load_dataset("word_ladder", "train")
    if train_dataset is None:
        print("Train dataset 'word_ladder' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return
    
    test_dataset = DatasetRegistry.load_dataset("word_ladder", "test")
    if test_dataset is None:
        print("Test dataset 'word_ladder' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return

    workflow_args = {
        "n_solutions": 1,
        "n_turns": 4,  # Number of turns with feedback refinement
        "n_prev_attempts": 4,  # Number of previous attempts to include in prompt
        "cm_description_only": _cm_description_only,  # If True, CM only describes previous attempts; if False, CM provides guidance
        "reward_function": word_ladder_reward_fn,  # Use default eval=False for training (partial credit)
        "freeze_cm": _freeze_cm,
        "use_role_advnorm": _use_role_advnorm,
        "solver_system_prompt": SOLVER_SYSTEM_PROMPT,
        "cm_system_prompt": CM_SYSTEM_PROMPT,
    }
    
    trainer = AgentTrainer(
        workflow_class=SolverCMWorkflow,
        workflow_args=workflow_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()