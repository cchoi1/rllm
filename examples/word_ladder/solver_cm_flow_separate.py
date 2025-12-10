import asyncio
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.engine import ModelOutput, RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.workflows.workflow import Workflow


@dataclass
class WordLadderResult:
    """Result returned by the word ladder verifier."""

    is_correct: bool
    feedback: str
    metadata: Dict

    @property
    def reward(self) -> float:
        return 1.0 if self.is_correct else 0.0


# Type alias: given a task dict and a solver "action" (solution as str),
# return a WordLadderResult.
VerifierFn = Callable[[Dict, str], WordLadderResult]


class Solver:
    def __init__(self, rollout_engine: RolloutEngine, **kwargs):
        self.rollout_engine = rollout_engine

    async def generate_solution(
        self,
        problem: str,
        feedback: str | None = None,
        previous_solution: str | None = None,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
        cm_feedback: str | None = None,
    ) -> Trajectory:
        # If CM feedback is provided, only show CM feedback (CM synthesizes previous attempts)
        if cm_feedback:
            user_content = (
                f"{problem}\n\n"
                f"ContextManager feedback:\n{cm_feedback}\n\n"
                "Revise your approach based on the ContextManager's guidance. Output the final answer within <answer>...</answer>."
            )
        elif previous_attempts and len(previous_attempts) > 0:
            # Build prompt with multiple previous attempts (when CM is not used)
            user_content = f"{problem}\n\n"
            user_content += "You have previously attempted this problem:\n\n"
            # Show newest first (reverse order)
            for idx, (attempt_solution, attempt_feedback) in enumerate(reversed(previous_attempts), 1):
                user_content += f"Attempt {idx}:\n{attempt_solution}\n\n"
                user_content += f"Feedback for Attempt {idx}:\n{attempt_feedback}\n\n"
            user_content += "Revise your approach based on all previous attempts and feedback. Output the final answer within <answer>...</answer>."
        elif feedback:
            # Backward compatibility: single previous attempt (when CM is not used)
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
        print(user_content)
        
        messages = [
            {
                "role": "user",
                "content": user_content,
            }
        ]
        print(user_content)
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        print(output.content)
        
        # Mark solver steps as non-trainable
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
                    info={"trainable": False},  # Mark solver steps as non-trainable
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
        cm_feedback: str | None = None,
    ) -> List[Trajectory]:
        tasks = [
            asyncio.create_task(
                self.generate_solution(
                    problem,
                    feedback=feedback,
                    previous_solution=previous_solution,
                    previous_attempts=previous_attempts,
                    cm_feedback=cm_feedback,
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


class ContextManager:
    """Trainable agent that provides actionable feedback to the Solver."""

    def __init__(self, rollout_engine: RolloutEngine, description_only: bool = False, **kwargs):
        self.rollout_engine = rollout_engine
        self.description_only = description_only

    async def give_feedback(
        self,
        problem: str,
        previous_solution: Optional[str],
        feedback: str,
        turn_index: int,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
    ) -> Trajectory:
        messages = [
            {
                "role": "user",
                "content": self._build_cm_prompt(
                    problem=problem,
                    previous_solution=previous_solution,
                    feedback=feedback,
                    turn_index=turn_index,
                    previous_attempts=previous_attempts,
                ),
            }
        ]
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        cm_feedback = self._parse_feedback(output.content)
        return Trajectory(
            name="context_manager",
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
                    action=cm_feedback,
                    model_output=output,
                    # CM steps are trainable (no info={"trainable": False})
                )
            ],
        )

    def _build_cm_prompt(
        self,
        problem: str,
        previous_solution: Optional[str],
        feedback: str,
        turn_index: int,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
    ) -> str:
        if self.description_only:
            # Mode 1: Describe previous failed attempts
            prompt = (
                "You are the ContextManager for a word ladder solving agent. "
                "Describe what went wrong in the solver's previous attempt(s). "
                "Summarize the errors and issues observed.\n\n"
                f"Turn: {turn_index}\n"
                f"Problem:\n{problem}\n"
            )
            
            # Include previous attempts if provided
            if previous_attempts and len(previous_attempts) > 0:
                prompt += "\nSolver's previous attempts:\n"
                # previous_attempts is ordered oldest first, newest last
                # We want to show newest first (Attempt 1), oldest last
                for idx, (attempt_solution, attempt_feedback) in enumerate(reversed(previous_attempts), 1):
                    prompt += f"\nAttempt {idx}:\n{attempt_solution}\n\n"
                    prompt += f"Feedback for Attempt {idx}:\n{attempt_feedback}\n\n"
            else:
                # Fallback to single previous solution (backward compatibility)
                if previous_solution:
                    prompt += f"\nSolver's previous attempt:\n{previous_solution}\n\n"
            
            prompt += f"Verifier feedback:\n{feedback}\n\n"
            prompt += (
                "Describe what went wrong in the previous attempt(s). "
                "Focus on summarizing the errors, issues, and what was incorrect. "
                "Do not provide guidance on what to try next.\n\n"
                "Return your description inside <feedback>...</feedback> tags only."
            )
        else:
            # Mode 2: Generate guidance for what to try next (original mode)
            prompt = (
                "You are the ContextManager guiding a word ladder solving agent. "
                "Study the problem, the solver's attempt(s), and verifier feedback. "
                "Write precise, *actionable* guidance that will most improve the next attempt.\n\n"
                "Provide guidance only; do not provide the solution or answer.\n\n"
                f"Turn: {turn_index}\n"
                f"Problem:\n{problem}\n"
            )
            
            # Include previous attempts if provided
            if previous_attempts and len(previous_attempts) > 0:
                prompt += "\nSolver's previous attempts:\n"
                # previous_attempts is ordered oldest first, newest last
                # We want to show newest first (Attempt 1), oldest last
                for idx, (attempt_solution, attempt_feedback) in enumerate(reversed(previous_attempts), 1):
                    prompt += f"\nAttempt {idx}:\n{attempt_solution}\n\n"
                    prompt += f"Feedback for Attempt {idx}:\n{attempt_feedback}\n\n"
            else:
                # Fallback to single previous solution (backward compatibility)
                if previous_solution:
                    prompt += f"\nSolver's previous attempt:\n{previous_solution}\n\n"
            
            prompt += f"Feedback:\n{feedback}\n\n"
            prompt += (
                "Constraints:\n"
                "- Be concise (<= 10 bullet points).\n"
                "- Focus on *root causes* and concrete fixes (word selection, step-by-step progression, valid transformations).\n"
                "- If feedback reveals specific errors, propose exact improvements.\n"
                "- Avoid restating the problem.\n\n"
                "Return your advice inside <feedback>...</feedback> tags only."
            )
        return prompt

    def _parse_feedback(self, response: str) -> str:
        m = re.search(r"<feedback>(.*?)</feedback>", response, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else response.strip()


class SolverCMWorkflow(Workflow):
    """
    Workflow that:
      1) Spawns N solver attempts in parallel (round 1)
      2) Scores each attempt with the provided RewardFunction
      3) For subsequent rounds (if n_turns > 1), uses ContextManager feedback and previous attempts to refine
      4) Selects the best attempt by reward across all rounds
      5) Returns an Episode containing all solver and CM trajectories and metrics
    
    This version uses separate engines for Solver (frozen) and CM (trainable).
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,  # CM engine (trainable)
        reward_function: RewardFunction | None = None,
        verifier: VerifierFn | None = None,  # Not used, kept for backward compatibility
        n_solutions: int = 1,
        n_turns: int = 1,
        n_prev_attempts: int = 1,
        cm_description_only: bool = False,
        solver_rollout_engine: Optional[RolloutEngine] = None,  # Solver engine (frozen, optional)
        **kwargs,
    ):
        super().__init__(rollout_engine, **kwargs)
        self.n_solutions = n_solutions
        self.reward_function = reward_function
        self.verifier = verifier  # Not used, kept for backward compatibility
        self.n_turns = n_turns
        self.n_prev_attempts = n_prev_attempts
        
        # Use separate solver engine if provided, otherwise use CM engine (but mark as non-trainable)
        solver_engine = solver_rollout_engine if solver_rollout_engine is not None else rollout_engine
        self.solver = Solver(solver_engine)
        self.cm = ContextManager(rollout_engine, description_only=cm_description_only)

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
            raise ValueError("SolverCMWorkflow requires a reward_function.")

        self.reset(task, uid)
        problem = task["question"]

        all_trajectories: List[Trajectory] = []
        all_results = []
        cm_rewards = []  # Track CM rewards
        best_reward = float("-inf")
        best_is_correct = False
        best_traj_idx = 0

        # Track previous attempts: list of (solution, feedback) tuples
        previous_attempts_list: List[Tuple[str, str]] = []
        
        # Backward compatibility: single feedback and previous_solution
        feedback: str | None = None
        previous_solution: str | None = None
        cm_feedback: str | None = None
        result_before_cm = None  # Track correctness before CM for delta reward
        
        for turn in range(1, self.n_turns + 1):
            # Prepare previous attempts for this turn
            # If CM feedback is present, don't pass previous_attempts to solver (CM synthesizes them)
            previous_attempts = None
            if cm_feedback is None and self.n_prev_attempts > 0 and len(previous_attempts_list) > 0:
                # Get the last n_prev_attempts (most recent last)
                previous_attempts = previous_attempts_list[-self.n_prev_attempts:]
            
            # Generate solutions for this turn
            solver_trajectories = await self.solver.generate_solutions(
                problem,
                n_solutions=self.n_solutions,
                feedback=feedback,
                previous_solution=previous_solution,
                previous_attempts=previous_attempts,
                cm_feedback=cm_feedback,
            )
            all_trajectories.extend(solver_trajectories)

            # Score each attempt in this turn
            turn_results = []
            for traj in solver_trajectories:
                step = traj.steps[0]
                solution = step.action
                result = self.reward_function(task, solution)
                step.reward = 0.0  # Solver steps have 0 reward (non-trainable)
                turn_results.append((traj, result))
                all_results.append(result)

                # Track best overall
                if result.reward > best_reward:
                    best_reward = result.reward
                    best_is_correct = result.is_correct
                    best_traj_idx = len(all_trajectories) - len(solver_trajectories) + solver_trajectories.index(traj)

            # Update CM reward from previous turn (delta: after CM vs before CM)
            if result_before_cm is not None:
                # Find the last CM trajectory and update its reward
                for traj in reversed(all_trajectories):
                    if traj.name == "context_manager" and traj.steps[0].reward == 0.0:
                        # Calculate delta: correctness after CM - correctness before CM
                        best_turn_traj, best_turn_result = max(turn_results, key=lambda x: x[1].reward)
                        if result_before_cm.is_correct:
                            delta = 0.0  # CM shouldn't be rewarded if solver was already correct
                        else:
                            delta = float(best_turn_result.is_correct) - float(result_before_cm.is_correct)
                        traj.steps[0].reward = float(delta)
                        cm_rewards.append(float(delta))  # Track CM reward
                        break

            # Prepare feedback and previous solution for next turn (if not last turn)
            if turn < self.n_turns:
                # Use the best result from this turn to generate feedback
                best_turn_traj, best_turn_result = max(turn_results, key=lambda x: x[1].reward)
                formatted_feedback = self._format_feedback(best_turn_result)
                best_solution = best_turn_traj.steps[0].action
                
                # Track correctness before CM for delta reward calculation
                result_before_cm = best_turn_result
                
                # CM feedback (trainable step)
                # Prepare previous attempts for CM
                cm_previous_attempts = previous_attempts_list[-self.n_prev_attempts:] if self.n_prev_attempts > 0 and len(previous_attempts_list) > 0 else None
                
                cm_traj = await self.cm.give_feedback(
                    problem=problem,
                    previous_solution=best_solution,
                    feedback=formatted_feedback,
                    turn_index=turn,
                    previous_attempts=cm_previous_attempts,
                )
                all_trajectories.append(cm_traj)
                cm_feedback = cm_traj.steps[0].action
                
                # CM reward will be set in the next turn based on delta
                cm_traj.steps[0].reward = 0.0  # Placeholder, will be updated in next turn
                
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
            else:
                # Last turn: print final solution
                best_turn_traj, best_turn_result = max(turn_results, key=lambda x: x[1].reward)
                best_solution = best_turn_traj.steps[0].action
                
                # Last turn: update CM reward from previous turn if applicable
                if result_before_cm is not None:
                    # Find the last CM trajectory and update its reward
                    for traj in reversed(all_trajectories):
                        if traj.name == "context_manager" and traj.steps[0].reward == 0.0:
                            # Calculate delta: final correctness - correctness before CM
                            if result_before_cm.is_correct:
                                delta = 0.0
                            else:
                                delta = float(best_is_correct) - float(result_before_cm.is_correct)
                            traj.steps[0].reward = float(delta)
                            cm_rewards.append(float(delta))  # Track CM reward
                            break

        # Metrics
        # Attempt-level accuracy: average reward over all solver attempts
        solver_attempt_acc = (sum(r.reward for r in all_results) / len(all_results)) if all_results else 0.0
        # Task-level accuracy: whether the solver ever produced a correct solution
        solver_acc = float(best_is_correct)
        cm_reward = (sum(cm_rewards) / len(cm_rewards)) if cm_rewards else 0.0

        # Return episode
        return Episode(
            id=uid,
            task=task,
            trajectories=all_trajectories,
            is_correct=best_is_correct,
            metrics={
                "solver_acc": solver_acc,                  # task-level accuracy (0.0 or 1.0)
                "cm_reward": cm_reward,                    # average CM reward (delta correctness)
            },
        )