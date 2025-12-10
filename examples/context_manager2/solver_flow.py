import asyncio
import re
from typing import List, Optional, Tuple

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.engine import ModelOutput, RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.workflows.workflow import Workflow


class Solver:
    def __init__(self, rollout_engine: RolloutEngine, language: str = "python", **kwargs):
        self.rollout_engine = rollout_engine
        self.language = language

    async def generate_solution(
        self,
        problem: str,
        feedback: str | None = None,
        previous_solution: str | None = None,
        previous_attempts: Optional[List[Tuple[str, str]]] = None,
    ) -> Trajectory:
        """
        Generate a single solution attempt for the given code problem.

        - If `previous_attempts` is provided, they are shown (most recent last)
          along with their feedback.
        - Otherwise, if `feedback` + `previous_solution` are provided, they are shown.
        - Otherwise, we just show the base problem.

        The model is instructed to output code within fenced code blocks.
        """
        if previous_attempts and len(previous_attempts) > 0:
            # Build prompt with multiple previous attempts
            user_content = f"{problem}\n\n"
            user_content += "You have previously attempted this problem:\n\n"
            # Show newest first (reverse order)
            for idx, (attempt_solution, attempt_feedback) in enumerate(
                reversed(previous_attempts), 1
            ):
                user_content += f"Attempt {idx}:\n```{self.language}\n{attempt_solution}\n```\n\n"
                user_content += f"Feedback for Attempt {idx}:\n{attempt_feedback}\n\n"
            user_content += (
                "Revise your approach based on all previous attempts and feedback. "
                f"Output your complete solution as a single fenced code block:\n```{self.language}\n<your code>\n```"
            )
        elif feedback:
            # Backward compatibility: single previous attempt
            user_content = (
                f"{problem}\n\n"
                f"You previously attempted this problem:\n"
                f"```{self.language}\n{previous_solution}\n```\n\n"
                f"Here is feedback:\n"
                f"{feedback}\n\n"
                "Revise your approach and try again. "
                f"Output your complete solution as a single fenced code block:\n```{self.language}\n<your code>\n```"
            )
        else:
            user_content = (
                f"{problem}\n\n"
                f"Output your complete solution as a single fenced code block:\n```{self.language}\n<your code>\n```"
            )

        messages = [
            {
                "role": "user",
                "content": user_content,
            }
        ]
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
        """
        Generate multiple solutions in parallel for the same problem and context.
        """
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
        """
        Extract code from fenced code blocks in the model's response.
        Returns the full response if no code block is found (code_reward_fn can handle markdown).
        """
        # Try to find code blocks
        match = re.search(r"```[a-zA-Z0-9_\-]*\n(.*?)```", response, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Return full response if no code block found (code_reward_fn can extract code from markdown)
        return response.strip()


class SolverWorkflow(Workflow):
    """
    Workflow that:
      1) Spawns N solver attempts in parallel (round 1)
      2) Scores each attempt with the provided RewardFunction
      3) For subsequent rounds (if n_turns > 1), uses feedback from previous round to refine
      4) Selects the best attempt by reward across all rounds
      5) Returns an Episode containing all solver trajectories and metrics

    The RewardFunction is expected to return an object with:
      - reward: float
      - is_correct: bool
      - metadata: dict with optional keys:
          * "all_passed": bool indicating if all tests passed
          * "passed_tests": int number of tests passed
          * "total_tests": int total number of tests
          * "test_results": list of test result dicts
          * "error": str describing parsing/execution errors
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        n_solutions: int = 1,
        reward_function: RewardFunction | None = None,
        n_turns: int = 1,
        n_prev_attempts: int = 1,
        language: str = "python",
        **kwargs,
    ):
        super().__init__(rollout_engine, **kwargs)
        self.n_solutions = n_solutions
        self.reward_function = reward_function
        self.n_turns = n_turns
        self.n_prev_attempts = n_prev_attempts
        self.language = language
        self.solver = Solver(rollout_engine, language=language)

    def _format_feedback(self, result) -> str:
        """
        Format feedback from RewardFunction result for the next turn.
        """
        metadata = result.metadata or {}
        all_passed = metadata.get("all_passed", False)
        passed_tests = metadata.get("passed_tests", 0)
        total_tests = metadata.get("total_tests", 0)
        error = metadata.get("error", "")
        test_results = metadata.get("test_results", [])

        # Correct solution: short, positive feedback
        if all_passed:
            return (
                "Your solution is correct! All tests passed. "
                "You may still double-check your reasoning, "
                "but no further changes are required."
            )

        feedback_parts: List[str] = []

        # Test results summary
        if total_tests > 0:
            feedback_parts.append(
                f"Tests passed: {passed_tests}/{total_tests}"
            )
        else:
            feedback_parts.append("No tests were executed.")

        # Error message from the reward function (e.g., parsing or execution errors)
        if error:
            feedback_parts.append(f"Error: {error}")

        # Detailed test feedback if available
        if test_results:
            failed_tests = [t for t in test_results if not t.get("passed", True)]
            if failed_tests:
                feedback_parts.append("\nFailed test cases:")
                for i, test in enumerate(failed_tests[:3], 1):  # Show up to 3 failed tests
                    feedback_parts.append(f"\nTest {i}:")
                    if "input" in test:
                        feedback_parts.append(f"  Input: {test['input']}")
                    if "expected" in test:
                        feedback_parts.append(f"  Expected: {test['expected']}")
                    if "output" in test and test["output"] is not None:
                        feedback_parts.append(f"  Actual: {test['output']}")
                    if "error_message" in test and test["error_message"]:
                        feedback_parts.append(f"  Error: {test['error_message']}")

        # Fallback if nothing useful was added
        if len(feedback_parts) == 1:
            feedback_parts.append("Please review your solution and try again.")

        return "\n".join(feedback_parts)

    async def run(self, task: dict, uid: str, **kwargs) -> Episode:
        if self.reward_function is None:
            raise ValueError("SolverWorkflow requires a reward_function.")

        self.reset(task, uid)
        problem = task.get("question") or task.get("problem") or task.get("prompt", "")

        all_trajectories: List[Trajectory] = []
        all_results = []
        best_reward = float("-inf")
        best_is_correct = False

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
                previous_attempts = previous_attempts_list[-self.n_prev_attempts :]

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
                # Prepare task_info for code_reward_fn
                task_info = {
                    "data_source": task.get("data_source", "livecodebench"),
                    "ground_truth": task.get("ground_truth"),
                    "question": problem,
                }
                result = self.reward_function(task_info, solution)
                step.reward = result.reward
                turn_results.append((traj, result))
                all_results.append(result)

                # Track best overall
                if result.reward > best_reward:
                    best_reward = result.reward
                    best_is_correct = result.is_correct

            # Prepare feedback and previous solution for next turn (if not last turn)
            if turn < self.n_turns:
                # Use the best result from this turn to generate feedback
                best_turn_traj, best_turn_result = max(
                    turn_results, key=lambda x: x[1].reward
                )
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
        solver_acc = (
            sum(r.reward for r in all_results) / len(all_results)
            if all_results
            else 0.0
        )

        # Return episode
        return Episode(
            id=uid,
            task=task,
            trajectories=all_trajectories,
            is_correct=best_is_correct,
            metrics={
                "solver_acc": solver_acc,  # average reward over all attempts
            },
        )