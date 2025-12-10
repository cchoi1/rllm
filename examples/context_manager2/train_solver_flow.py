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
from rllm.rewards.reward_fn import code_reward_fn


def register_deepcoder_chunked_dataset():
    """Register the chunked DeepCoder dataset for training."""
    
    # Path to the chunked DeepCoder dataset in rllm/data/datasets/
    deepcoder_chunks_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),  # Go up to rllm root
        "rllm", 
        "data", 
        "datasets", 
        "deepcoder_verl_chunks"
    )
    
    if not os.path.exists(deepcoder_chunks_dir):
        print(f"DeepCoder chunks directory not found: {deepcoder_chunks_dir}")
        print("Please run prepare_deepcoder_data.py first to generate the chunks.")
        return None, None
    
    print(f"Registering chunked DeepCoder dataset from: {deepcoder_chunks_dir}")
    
    # Register training chunks
    train_dataset = DatasetRegistry.register_chunked_dataset(
        name="deepcoder_chunked",
        chunks_dir=deepcoder_chunks_dir,
        split="train"
    )
    
    # Register test chunks
    test_dataset = DatasetRegistry.register_chunked_dataset(
        name="deepcoder_chunked",
        chunks_dir=deepcoder_chunks_dir,
        split="test"
    )
    
    print(f"Registered chunked dataset: {train_dataset.name}")
    print(f"Available splits: {DatasetRegistry.get_dataset_splits('deepcoder_chunked')}")
    
    return train_dataset, test_dataset


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    train_dataset, _ = register_deepcoder_chunked_dataset()
    if train_dataset is None:
        print("Failed to register DeepCoder chunked dataset.")
        return
    
    test_dataset = DatasetRegistry.load_dataset("lcb", "test")
    if test_dataset is None:
        print("Test dataset 'lcb' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return

    trainer = AgentTrainer(
        workflow_class=SolverWorkflow,
        workflow_args={
            "n_solutions": 1,
            "n_turns": 4,  # Number of turns with feedback refinement
            "n_prev_attempts": 4,  # Number of previous attempts to include in prompt
            "reward_function": code_reward_fn,
            "language": "python",
        },
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()

