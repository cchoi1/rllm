"""
Training script for Word Ladder Context Manager workflow with separate engines.

This script trains a ContextManager (CM) that provides feedback to a Solver on word ladder problems.
The Solver uses a separate frozen engine, while only the CM is trained.

To use a separate frozen model for the Solver, set `solver_model_path` in your config:

    python train_solver_cm_flow_separate.py solver_model_path=/path/to/solver/model ...

This will create a separate VerlEngine for the solver with the specified model, while the CM
continues to use the trainable engine specified in `actor_rollout_ref.model.path`.

Note: Using a separate solver engine requires additional GPU memory to load both models.
Make sure you have sufficient GPU resources or adjust your resource allocation accordingly.
"""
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
from rllm.trainer.verl.agent_workflow_trainer import AgentWorkflowPPOTrainer
from examples.word_ladder.solver_cm_flow_separate import SolverCMWorkflow


# Parse custom arguments before Hydra processes them
# Remove --cm-description-only from sys.argv so Hydra doesn't see it
_cm_description_only = False
if "--cm-description-only" in sys.argv:
    _cm_description_only = True
    sys.argv.remove("--cm-description-only")


class WordLadderCMWorkflowTrainer(AgentWorkflowPPOTrainer):
    """Custom trainer that creates separate solver engine if solver_model_path is specified."""
    
    def init_workers(self):
        # First, call super().init_workers() to initialize base workers
        # This sets up actor_rollout_wg and other worker groups
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        RayPPOTrainer.init_workers(self)
        
        # Check if we need to create a separate solver engine
        solver_model_path = getattr(self.config, "solver_model_path", None)
        
        if solver_model_path is not None:
            print(f"Creating separate solver engine with model: {solver_model_path}")
            
            # Import necessary modules
            from omegaconf import OmegaConf
            from verl.experimental.agent_loop import AgentLoopManager
            from verl.trainer.ppo.ray_trainer import (
                RayClassWithInitArgs,
                create_colocated_worker_cls,
                Role,
            )
            from rllm.engine.rollout.verl_engine import VerlEngine
            from verl.utils.fs import copy_to_local
            from verl.utils import hf_tokenizer
            
            # Create a copy of config with solver model path
            solver_config = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
            solver_config.actor_rollout_ref.model.path = solver_model_path
            
            # Download solver model and create tokenizer
            solver_local_path = copy_to_local(solver_model_path, use_shm=solver_config.actor_rollout_ref.model.get("use_shm", False))
            trust_remote_code = solver_config.data.get("trust_remote_code", False)
            solver_tokenizer = hf_tokenizer(solver_local_path, trust_remote_code=trust_remote_code)
            
            # Create solver worker group
            # Reuse the same resource pool but create a separate worker group
            solver_actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=solver_config.actor_rollout_ref,
                role="actor_rollout"
            )
            
            # Use the same resource pool as the main trainer
            solver_resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            solver_class_dict = {"actor_rollout": solver_actor_rollout_cls}
            solver_worker_dict_cls = create_colocated_worker_cls(class_dict=solver_class_dict)
            
            # Create solver worker group with unique name prefix
            solver_wg_kwargs = {
                "name_prefix": f"{self.actor_rollout_wg.name_prefix}_solver",
                "config": solver_config,
                "tokenizer": solver_tokenizer,
                "device_name": self.device_name,
            }
            solver_wg_dict = self.ray_worker_group_cls(
                resource_pool=solver_resource_pool,
                ray_cls_with_init=solver_worker_dict_cls,
                **solver_wg_kwargs,
            )
            solver_actor_rollout_wg = solver_wg_dict.spawn(prefix_set=["actor_rollout"])["actor_rollout"]
            solver_actor_rollout_wg.init_model()
            
            # Create solver AsyncLLMServerManager
            solver_async_rollout_manager = AgentLoopManager(
                config=solver_config,
                worker_group=solver_actor_rollout_wg,
            )
            
            # Create solver VerlEngine
            solver_engine = VerlEngine(
                config=solver_config,
                rollout_manager=solver_async_rollout_manager,
                tokenizer=solver_tokenizer,
            )
            
            # Update workflow_args to include solver_engine
            self.workflow_args = self.workflow_args or {}
            self.workflow_args["solver_rollout_engine"] = solver_engine
            
            # Store solver engine for cleanup
            self.solver_engine = solver_engine
            self.solver_async_rollout_manager = solver_async_rollout_manager
            self.solver_actor_rollout_wg = solver_actor_rollout_wg
        
        # Now create the workflow engine (the rest of AgentWorkflowPPOTrainer.init_workers)
        from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
        from rllm.engine.rollout.verl_engine import VerlEngine
        
        rollout_engine = VerlEngine(
            config=self.config,
            rollout_manager=self.async_rollout_manager,
            tokenizer=self.tokenizer,
        )
        
        self.agent_execution_engine = AgentWorkflowEngine(
            workflow_cls=self.workflow_class,
            workflow_args=self.workflow_args,
            rollout_engine=rollout_engine,  # CM engine (trainable)
            config=self.config,
            n_parallel_tasks=self.config.rllm.workflow.n_parallel_tasks,
            retry_limit=self.config.rllm.workflow.retry_limit,
        )
        
        # init workflow workers
        import asyncio
        asyncio.run_coroutine_threadsafe(self.agent_execution_engine.initialize_pool(), self._loop).result()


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

    # Monkey-patch AgentWorkflowPPOTrainer to use our custom init_workers
    from rllm.trainer.verl.agent_workflow_trainer import AgentWorkflowPPOTrainer
    
    # Store the original method
    original_init_workers = AgentWorkflowPPOTrainer.init_workers
    
    # Replace with our custom method
    AgentWorkflowPPOTrainer.init_workers = WordLadderCMWorkflowTrainer.init_workers
    
    try:
        trainer = AgentTrainer(
            workflow_class=SolverCMWorkflow,
            workflow_args={
                "n_solutions": 1,
                "n_turns": 4,  # Number of turns with feedback refinement
                "n_prev_attempts": 4,  # Number of previous attempts to include in prompt
                "cm_description_only": _cm_description_only,  # If True, CM only describes previous attempts; if False, CM provides guidance
                "reward_function": word_ladder_reward_fn,  # Use default eval=False for training (partial credit)
                # solver_rollout_engine will be created automatically if config.solver_model_path is set
                # Otherwise, solver will use rollout_engine (solver steps are marked as non-trainable)
            },
            config=config,
            train_dataset=train_dataset,
            val_dataset=test_dataset,
        )
        trainer.train()
    finally:
        # Restore original method
        AgentWorkflowPPOTrainer.init_workers = original_init_workers


if __name__ == "__main__":
    main()