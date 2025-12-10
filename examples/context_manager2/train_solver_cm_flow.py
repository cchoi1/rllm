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

from pathlib import Path

from rllm.data.dataset import DatasetRegistry
from rllm.rewards.reward_fn import code_reward_fn
from rllm.trainer.agent_trainer import AgentTrainer
from examples.context_manager2.solver_cm_flow import DeepCoderCMWorkflow, UnitTestResult, format_test_results

# Parse custom arguments before Hydra processes them
# Remove --cm-description-only from sys.argv so Hydra doesn't see it
_cm_description_only = False
_freeze_cm = False
_use_role_advnorm = False
if "--cm-description-only" in sys.argv:
    _cm_description_only = True
    sys.argv.remove("--cm-description-only")

if "--freeze-cm" in sys.argv:
    _freeze_cm = True
    sys.argv.remove("--freeze-cm")

if "--use-role-advnorm" in sys.argv:
    _use_role_advnorm = True
    sys.argv.remove("--use-role-advnorm")


def register_deepcoder_chunked_dataset():
    """Register the chunked DeepCoder dataset for training."""
    
    # Path to the chunked DeepCoder dataset in rllm/data/datasets/
    deepcoder_chunks_dir = "/scratch/m000123/context_manager_caroline/datasets/deepcoder_verl_chunks"
    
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

from pathlib import Path

from rllm.data.dataset import DatasetRegistry
from rllm.rewards.reward_fn import code_reward_fn
from rllm.trainer.agent_trainer import AgentTrainer
from examples.context_manager2.solver_cm_flow import DeepCoderCMWorkflow, UnitTestResult, format_test_results

def register_deepcoder_chunked_dataset():
    """Register the chunked DeepCoder dataset for training."""
    
    # Path to the chunked DeepCoder dataset
    deepcoder_chunks_dir = "/scratch/m000123/context_manager_caroline/datasets/deepcoder_verl_chunks"
    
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


def create_verifier(task_data_source: str = "livecodebench"):
    """Create a verifier function that wraps code_reward_fn and returns UnitTestResult."""
    def verifier(task: dict, code: str) -> UnitTestResult:
        # code_reward_fn will extract code from markdown itself
        # so we pass the full model response (which may contain markdown blocks)
        # Use code_reward_fn to evaluate
        task_info = {
            "data_source": task.get("data_source", task_data_source),
            "ground_truth": task.get("ground_truth"),
            "question": task.get("question") or task.get("problem") or task.get("prompt"),
        }
        
        reward_output = code_reward_fn(task_info, code)
        metadata = reward_output.metadata
        
        # Extract test results from metadata
        test_results = metadata.get("test_results", [])
        passed = metadata.get("passed_tests", 0)
        total = metadata.get("total_tests", 0)
        
        # Format feedback using format_test_results if test_results available
        if test_results:
            feedback = format_test_results(test_results)
        else:
            # Fallback feedback
            all_passed = metadata.get("all_passed", False)
            if all_passed:
                feedback = "All tests passed!"
            else:
                feedback = f"Tests passed: {passed}/{total}"
                if metadata.get("error"):
                    feedback += f"\nError: {metadata['error']}"
        
        return UnitTestResult(
            passed=passed,
            total=total,
            feedback=feedback,
            test_results=test_results if test_results else None,
        )
    
    return verifier


# Parse custom arguments before Hydra processes them
_freeze_cm = False
_use_role_advnorm = False
if "--freeze-cm" in sys.argv:
    _freeze_cm = True
    sys.argv.remove("--freeze-cm")

if "--use-role-advnorm" in sys.argv:
    _use_role_advnorm = True
    sys.argv.remove("--use-role-advnorm")

@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    train_dataset, _ = register_deepcoder_chunked_dataset()
    test_dataset = DatasetRegistry.load_dataset("lcb", "test")
    if test_dataset is None:
        print("Test dataset 'lcb' not found in registry.")
        print("Available datasets:", DatasetRegistry.list_datasets())
        return

    # Create verifier function
    verifier = create_verifier("livecodebench")
    
    # Workflow args
    # Note: During training, rollout_engine will be provided by the trainer (VerlEngine)
    # and passed to the workflow. Both Solver and ContextManager share the same rollout_engine
    # (shared weights) and are both trainable.
    workflow_args = {
        "verifier": verifier,
        "n_turns": 4,
        "n_prev_attempts": 4,
        "language": "python",
        "exclude_truncated": True,  # Exclude truncated responses from prompts
        "freeze_cm": _freeze_cm,
        "use_role_advnorm": _use_role_advnorm,
    }
    
    trainer = AgentTrainer(
        workflow_class=DeepCoderCMWorkflow,
        workflow_args=workflow_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=test_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()