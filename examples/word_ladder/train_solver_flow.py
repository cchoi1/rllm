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
from rllm.rewards.word_ladder_reward import word_ladder_reward_fn
from rllm.trainer.agent_trainer import AgentTrainer
from examples.word_ladder.solver_flow import SolverWorkflow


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

    trainer = AgentTrainer(
        workflow_class=SolverWorkflow,
        workflow_args={
            "n_solutions": 1,
            "n_turns": 4,  # Number of turns with feedback refinement
            "n_prev_attempts": 4,
            "reward_function": word_ladder_reward_fn,  # Use default eval=False for training (partial credit)
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()

