import asyncio
import re
from typing import List, Optional, Tuple

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.engine import ModelOutput, RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.workflows.workflow import Workflow


class Solver:
    def __init__(self, rollout_engine: RolloutEngine, **kwargs):
        self.rollout_engine = rollout_engine

    async def generate_solution(
        self,
        problem: str,
        feedback: str | None = None,
        previous_solution: str | None = None,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
    ) -> Trajectory:
        if previous_attempts and len(previous_attempts) > 0:
            # Build prompt with multiple previous attempts
            user_content = f"{problem}\n\n"
            user_content += "You have previously attempted this problem:\n\n"
            for idx, (attempt_solution, attempt_feedback) in enumerate(previous_attempts, 1):
                user_content += f"Attempt {idx}:\n{attempt_solution}\n\n"
                user_content += f"Feedback for Attempt {idx}:\n{attempt_feedback}\n\n"
            user_content += "Revise your approach based on all previous attempts and feedback. Output the final answer within <answer>...</answer>."
        elif feedback:
            # Backward compatibility: single previous attempt
            user_content = (
                f"{problem}\n\n"
                f"You previously attempted this problem:\n"
                f"{previous_solution}\n\n"
                f"Here is feedback:\n"
                f"{feedback}\n\n"
                "Revise your approach and try again. Output the final answer within <answer>...</answer>."
            )
        else:
            user_content = f"{problem}. Output the final answer within <answer>...</answer>"
        
        messages = [
            {
                "role": "user",
                "content": user_content,
            }
        ]
        print(f"messages: {messages}")
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        return Trajectory(
            name="solver",
            steps=[
                Step(
                    chat_completions=messages
                    + [
                        {
                            "role": "assistant",
                            "content": output.content,
                            "reasoning": output.reasoning,
                        }
                    ],
                    thought=output.reasoning,
                    action=self._parse_solver_response(output.content),
                    model_output=output,
                )
            ],
        )

    async def generate_solutions(
        self,
        problem: str,
        n_solutions: int = 2,
        feedback: str | None = None,
        previous_solution: str | None = None,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Trajectory]:
        tasks = [
            asyncio.create_task(
                self.generate_solution(
                    problem,
                    feedback=feedback,
                    previous_solution=previous_solution,
                    previous_attempts=previous_attempts,
                )
            )
            for _ in range(n_solutions)
        ]
        return await asyncio.gather(*tasks)

    def _parse_solver_response(self, response: str) -> str:
        match = re.search(r"<answer>(.*?)</answer>", response, re.IGNORECASE | re.DOTALL)
        if match:
            return f"<answer>{match.group(1).strip()}</answer>"
        return "No solution found"


class SolverWorkflow(Workflow):
    """
    Workflow that:
      1) Spawns N solver attempts in parallel (round 1)
      2) Scores each attempt with the provided RewardFunction
      3) For subsequent rounds (if n_turns > 1), uses feedback from previous round to refine
      4) Selects the best attempt by reward across all rounds
      5) Returns an Episode containing all solver trajectories and metrics
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        n_solutions: int = 1,
        reward_function: RewardFunction | None = None,
        n_turns: int = 1,
        n_prev_attempts: int = 1,
        **kwargs,
    ):
        super().__init__(rollout_engine, **kwargs)
        self.n_solutions = n_solutions
        self.reward_function = reward_function
        self.n_turns = n_turns
        self.n_prev_attempts = n_prev_attempts
        self.solver = Solver(rollout_engine)

    def _format_feedback(self, result) -> str:
        """Format feedback from reward function result for the next turn."""
        metadata = result.metadata or {}
        validation = metadata.get("validation", "unknown")
        error = metadata.get("error", "")
        ladder = metadata.get("ladder", [])
        score = metadata.get("score", 0.0)
        
        if validation == "correct_solution":
            return "Your solution is correct! Please review it one more time."
        
        feedback_parts = []
        
        if validation == "invalid_solution":
            feedback_parts.append("Your solution is invalid.")
            if error:
                feedback_parts.append(f"Error: {error}")
        elif validation == "valid_structure_partial_vocab":
            feedback_parts.append("Your solution has valid structure (correct start, end, and single-letter changes), but some words are not in the vocabulary.")
            if error:
                feedback_parts.append(f"Error: {error}")
            if ladder:
                feedback_parts.append(f"Your attempt: {' -> '.join(ladder)}")
            if score > 0.0:
                feedback_parts.append(f"Score: {score:.3f} (reduced due to vocabulary issues)")
        elif validation == "valid_format_but_incorrect":
            feedback_parts.append("Your solution has valid format but is incorrect.")
            if error:
                feedback_parts.append(f"Error: {error}")
            if ladder:
                feedback_parts.append(f"Your attempt: {' -> '.join(ladder)}")
        
        if not feedback_parts:
            feedback_parts.append("Please review your solution and try again.")
        
        return "\n".join(feedback_parts)

    async def run(self, task: dict, uid: str, **kwargs) -> Episode:
        if self.reward_function is None:
            raise ValueError("SolverWorkflow requires a reward_function.")

        self.reset(task, uid)
        problem = task["question"]

        all_trajectories: List[Trajectory] = []
        all_results = []
        best_reward = float("-inf")
        best_is_correct = False
        best_traj_idx = 0

        # Track previous attempts: list of (solution, feedback) tuples
        previous_attempts_list: List[Tuple[str, str]] = []
        
        # Backward compatibility: single feedback and previous_solution
        feedback: str | None = None
        previous_solution: str | None = None
        
        for turn in range(1, self.n_turns + 1):
            # Prepare previous attempts for this turn
            previous_attempts = None
            if self.n_prev_attempts > 0 and len(previous_attempts_list) > 0:
                # Get the last n_prev_attempts (most recent last)
                previous_attempts = previous_attempts_list[-self.n_prev_attempts:]
            
            # Generate solutions for this turn
            solver_trajectories = await self.solver.generate_solutions(
                problem,
                n_solutions=self.n_solutions,
                feedback=feedback,
                previous_solution=previous_solution,
                previous_attempts=previous_attempts,
            )
            all_trajectories.extend(solver_trajectories)

            # Score each attempt in this turn
            turn_results = []
            for traj in solver_trajectories:
                step = traj.steps[0]
                solution = step.action
                result = self.reward_function(task, solution)
                step.reward = result.reward
                turn_results.append((traj, result))
                all_results.append(result)

                # Track best overall
                if result.reward > best_reward:
                    best_reward = result.reward
                    best_is_correct = result.is_correct
                    best_traj_idx = len(all_trajectories) - len(solver_trajectories) + solver_trajectories.index(traj)

            # Prepare feedback and previous solution for next turn (if not last turn)
            if turn < self.n_turns:
                # Use the best result from this turn to generate feedback
                best_turn_traj, best_turn_result = max(turn_results, key=lambda x: x[1].reward)
                formatted_feedback = self._format_feedback(best_turn_result)
                best_solution = best_turn_traj.steps[0].action
                
                # Add to previous attempts list
                previous_attempts_list.append((best_solution, formatted_feedback))
                # Keep only the last n_prev_attempts
                if len(previous_attempts_list) > self.n_prev_attempts:
                    previous_attempts_list.pop(0)
                
                # Backward compatibility: set single feedback and previous_solution
                feedback = formatted_feedback
                previous_solution = best_solution
                
                # Early stop if we found a correct solution
                if best_turn_result.is_correct:
                    break

        # Metrics
        solver_acc = (sum(r.reward for r in all_results) / len(all_results)) if all_results else 0.0
        best_reward_final = best_reward if best_reward != float("-inf") else 0.0

        # Return episode
        return Episode(
            id=uid,
            task=task,
            trajectories=all_trajectories,
            is_correct=best_is_correct,
            metrics={
                "solver_acc": solver_acc,          # average reward over all attempts
            },
        )

