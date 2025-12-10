from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.engine import ModelOutput, RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.workflows.workflow import Workflow

###############################################################################
# Helper functions for formatting unit test results
###############################################################################

def truncatefn(s, length=300):
    """Truncate a string to a maximum length, showing middle ellipsis."""
    if isinstance(s, str):
        pass
    else:
        s = str(s)
    if len(s) <= length:
        return s
    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


def format_test_results(test_results: List[Dict], max_tests: int = 2) -> str:
    """Format test results to match code_agent.py format."""
    if not test_results:
        return "No test cases found. Please review your solution once more for correctness and efficiency, then output your final code if you're confident it's optimal."

    formatted_test_results = ""
    n_failed = 0
    for i, test in enumerate(test_results):
        if not test.get("passed", True):
            formatted_test_results += f"### Test {i + 1} failed\n"
            formatted_test_results += f"  Input: {truncatefn(test.get('input', ''))}\n"
            formatted_test_results += f"  Expected: {truncatefn(test.get('expected', ''))}\n"
            if "output" in test and test["output"] is not None:
                formatted_test_results += f"  Actual: {truncatefn(test['output'])}\n\n"
            if "error_message" in test and test["error_message"] is not None:
                formatted_test_results += f"  Error message: {truncatefn(test['error_message'])}\n"

            n_failed += 1
            if n_failed >= max_tests:
                break

    if n_failed > 0:
        return f"Here are the results on the public test cases:\n{formatted_test_results}\nSome test cases are still failing. Please carefully analyze the error patterns, revise your code to address these issues, and ensure your solution handles all the test cases correctly. Then, output your final code."
    else:
        return "Congratulations! You've successfully passed all test cases. Please carefully review your solution one more time to ensure it handles all edge cases properly. If you're confident your code is optimal, you can proceed with outputting your final solution."


@dataclass
class UnitTestResult:
    """Result returned by the DeepCoder verifier.

    Attributes
    ----------
    passed : int
        Number of tests passed by the candidate solution.
    total : int
        Total number of tests.
    feedback : str
        Textual feedback from the unit-test harness (stdout/stderr, failing
        cases, traceback, etc.). This is surfaced to the ContextManager.
    test_results : Optional[List[Dict]]
        Detailed test results list with input, expected, output, passed, error_message.
    """

    passed: int
    total: int
    feedback: str
    test_results: Optional[List[Dict]] = None

    @property
    def ratio(self) -> float:
        return 0.0 if self.total == 0 else self.passed / self.total


# Type alias: given a task dict and a solver "action" (candidate program as str),
# return a UnitTestResult.
VerifierFn = Callable[[Dict, str], UnitTestResult]


###############################################################################
# Solver (shares weights with ContextManager)
###############################################################################

class DeepCoderSolver:
    """Solver that proposes or refines a program.

    This class shares weights with the ContextManager via the shared RolloutEngine.
    It can be called multiple times in an episode.
    """

    def __init__(self, rollout_engine: RolloutEngine, *, language: str = "python"):
        self.rollout_engine = rollout_engine
        self.language = language

    async def initial_attempt(self, problem: str, io_spec: Optional[str] = None) -> Trajectory:
        messages = [
            {
                "role": "user",
                "content": self._build_initial_solver_prompt(problem, io_spec),
            }
        ]
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        code = self._parse_code_from_response(output.content)
        return Trajectory(
            name="solver",
            steps=[
                Step(
                    chat_completions=messages
                    + [{"role": "assistant", "content": output.content, "reasoning": getattr(output, "reasoning", None)}],
                    thought=getattr(output, "reasoning", None),
                    action=code,
                    model_response=output.content,  # Store full model response for verifier
                    model_output=output,
                )
            ],
        )

    async def refine_with_feedback(
        self,
        problem: str,
        previous_solution: Optional[str],
        unit_test_feedback: str,
        cm_feedback: Optional[str],
        io_spec: Optional[str] = None,
        truncation_info: Optional[str] = None,
    ) -> Trajectory:
        messages = [
            {
                "role": "user",
                "content": self._build_refine_solver_prompt(
                    problem=problem,
                    io_spec=io_spec,
                    previous_solution=previous_solution,
                    unit_test_feedback=unit_test_feedback,
                    cm_feedback=cm_feedback,
                    truncation_info=truncation_info,
                ),
            }
        ]
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        code = self._parse_code_from_response(output.content)
        return Trajectory(
            name="solver",
            steps=[
                Step(
                    chat_completions=messages
                    + [{"role": "assistant", "content": output.content, "reasoning": getattr(output, "reasoning", None)}],
                    thought=getattr(output, "reasoning", None),
                    action=code,
                    model_response=output.content,  # Store full model response for verifier
                    model_output=output,
                )
            ],
        )

    def _build_initial_solver_prompt(self, problem: str, io_spec: Optional[str]) -> str:
        # Match code_agent.py format: just the problem/question
        return problem

    def _build_refine_solver_prompt(
        self,
        problem: str,
        io_spec: Optional[str],
        previous_solution: Optional[str],
        unit_test_feedback: str,
        cm_feedback: Optional[str],
        truncation_info: Optional[str] = None,
    ) -> str:
        prompt = (
            "You are refining a program to pass DeepCoder unit tests. Consider the prior attempt, "
            "the failing test feedback, and the ContextManager's advice. Produce an improved *complete* program.\n\n"
            f"Problem:\n{problem}\n"
        )
        if io_spec:
            prompt += f"\nI/O Specification:\n{io_spec}\n"
        if previous_solution:
            prompt += f"\nPrevious attempt (code):\n```{self.language}\n{previous_solution}\n```\n"
        else:
            # previous_solution would only be None if we're excluding truncated, but this shouldn't happen here
            # since we're always passing the previous solution from the workflow
            prompt += "\n[Previous solution excluded due to truncation]\n"
        prompt += f"\nUnit test feedback:\n{unit_test_feedback}\n\n"
        if cm_feedback:
            prompt += f"ContextManager feedback:\n{cm_feedback}\n\n"
        else:
            if truncation_info:
                prompt += f"[ContextManager feedback excluded: {truncation_info}]\n\n"
            else:
                prompt += "[ContextManager feedback excluded due to truncation]\n\n"
        prompt += (
            "Return ONLY a single fenced code block with the full corrected program.\n"
            f"```{self.language}\n<program>\n```\n"
        )
        return prompt

    def _parse_code_from_response(self, response: str) -> str:
        # Prefer fenced code blocks
        fence = re.search(r"```[a-zA-Z0-9_\-]*\n(.*?)```", response, re.DOTALL)
        if fence:
            return fence.group(1).strip()
        # If no code block is found, return an empty string
        return ""


###############################################################################
# Trainable ContextManager (CM)
###############################################################################

class ContextManager:
    """Trainable agent that provides actionable feedback to the Solver.

    This class *is* trained. It uses the actor/rollout engine passed to the
    Workflow via super().__init__(rollout_engine). The CM should output
    feedback inside <feedback>...</feedback> tags.
    """

    def __init__(self, rollout_engine: RolloutEngine):
        self.rollout_engine = rollout_engine

    async def give_feedback(
        self,
        problem: str,
        previous_solution: Optional[str],
        unit_test_feedback: str,
        turn_index: int,
        io_spec: Optional[str] = None,
        truncation_info: Optional[str] = None,
        previous_attempts: Optional[List[Tuple[Optional[str], Optional[str]]]] = None,
    ) -> Trajectory:
        messages = [
            {
                "role": "user",
                "content": self._build_cm_prompt(
                    problem=problem,
                    io_spec=io_spec,
                    previous_solution=previous_solution,
                    unit_test_feedback=unit_test_feedback,
                    turn_index=turn_index,
                    truncation_info=truncation_info,
                    previous_attempts=previous_attempts,
                ),
            }
        ]
        output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        # Default: if CM response is truncated or unfinished thinking, do not pass feedback
        if output.finish_reason == "length" or ("<think>" in (output.text or output.content) and "</think>" not in (output.text or output.content)):
            feedback = ""
        else:
            feedback = self._parse_feedback(output.content)
        return Trajectory(
            name="context_manager",
            steps=[
                Step(
                    chat_completions=messages
                    + [{"role": "assistant", "content": output.content, "reasoning": getattr(output, "reasoning", None)}],
                    thought=getattr(output, "reasoning", None),
                    action=feedback,
                    model_output=output,
                )
            ],
        )

    # ---------------------- prompt & parse helpers ---------------------- #

    def _build_cm_prompt(
        self,
        problem: str,
        io_spec: Optional[str],
        previous_solution: Optional[str],
        unit_test_feedback: str,
        turn_index: int,
        truncation_info: Optional[str] = None,
        previous_attempts: Optional[List[Tuple[Optional[str], Optional[str]]]] = None,
    ) -> str:
        prompt = (
            "You are the ContextManager guiding a program synthesis agent. "
            "Study the problem, the solver's attempt(s), and unit-test feedback. "
            "Write precise, *actionable* guidance that will most improve the next attempt.\n\n"
            "Provide guidance only; do not provide code, pseudocode, or code-like snippets.\n\n"
            f"Turn: {turn_index}\n"
            f"Problem:\n{problem}\n"
        )
        if io_spec:
            prompt += f"\nI/O Specification:\n{io_spec}\n"
        
        # Include previous attempts if provided
        if previous_attempts and len(previous_attempts) > 0:
            prompt += "\nSolver's previous attempts:\n"
            # previous_attempts is ordered oldest first, newest last
            # We want to show newest first (Attempt 1), oldest last
            for idx, (attempt_solution, attempt_truncation_info) in enumerate(reversed(previous_attempts), 1):
                if attempt_solution:
                    prompt += f"\nAttempt {idx}:\n```python\n{attempt_solution}\n```\n"
                else:
                    if attempt_truncation_info:
                        prompt += f"\nAttempt {idx}: [Excluded: {attempt_truncation_info}]\n"
                    else:
                        prompt += f"\nAttempt {idx}: [Excluded due to truncation]\n"
            prompt += "\n"
        else:
            # Fallback to single previous solution (backward compatibility)
            if previous_solution:
                prompt += f"\nSolver's previous program:\n```python\n{previous_solution}\n```\n\n"
            else:
                if truncation_info:
                    prompt += f"\n[Solver's previous program excluded: {truncation_info}]\n\n"
                else:
                    prompt += "\n[Solver's previous program excluded due to truncation]\n\n"
        
        prompt += f"Unit-test feedback (failures, traces, diffs, etc.):\n{unit_test_feedback}\n\n"
        prompt += (
            "Constraints:\n"
            "- Be concise (<= 10 bullet points).\n"
            "- Focus on *root causes* and concrete fixes (variable names, loops, boundary conditions, types, I/O).\n"
            "- If tests reveal specific failing cases, propose exact code changes.\n"
            "- Avoid restating the problem.\n\n"
            "Return your advice inside <feedback>...</feedback> tags only."
        )
        return prompt

    def _parse_feedback(self, response: str) -> str:
        m = re.search(r"<feedback>(.*?)</feedback>", response, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else response.strip()


###############################################################################
# Workflow: train both Solver and ContextManager with shared weights, 4 CM↔Solver turns on DeepCoder
###############################################################################

class DeepCoderCMWorkflow(Workflow):
    """Workflow that trains both Solver and ContextManager on DeepCoder with shared weights.

    - Both Solver and ContextManager use the same RolloutEngine (shared weights).
    - Each episode runs up to `n_turns` CM↔Solver cycles:
        1) Solver attempts a program.
        2) Verifier runs tests and produces textual feedback.
        3) CM gives feedback based on (problem, previous program, test feedback).
        4) Solver refines using CM advice.
      The reward for each CM step is the *delta in unit-test pass ratio* between
      the solver attempt after CM advice and the solver attempt before CM advice.

    Notes
    -----
    * Both Solver and ContextManager share the same model weights via the shared rollout_engine.
    * You can filter which trajectories to train by trajectory name if needed.
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        *,
        verifier: VerifierFn,
        reward_function: Optional[RewardFunction] = None,
        n_turns: int = 4,
        language: str = "python",
        exclude_truncated: bool = False,
        n_prev_attempts: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(rollout_engine, **kwargs)
        self.n_turns = n_turns
        self.verifier = verifier
        self.reward_function = reward_function  # optional override
        self.solver = DeepCoderSolver(rollout_engine, language=language)
        self.cm = ContextManager(rollout_engine)
        self.exclude_truncated = exclude_truncated
        self.n_prev_attempts = n_prev_attempts  # Number of previous attempts to include in CM prompt
        # Store max_response_length from engine for truncation messages
        self.max_response_length = getattr(rollout_engine, "max_response_length", None)

    # ---------------------- core episode logic ---------------------- #

    async def run(self, task: Dict, uid: str, **kwargs) -> Episode:
        self.reset(task, uid)

        # Expect these keys in DeepCoder tasks (adjust if your loader differs)
        problem: str = task.get("question") or task.get("problem") or task["prompt"]
        io_spec: Optional[str] = task.get("io_spec")  # optional (depends on dataset view)

        trajectories: List[Trajectory] = []
        metrics: Dict[str, float] = {}
        cm_total_reward: float = 0.0
        solver_ever_correct: bool = False

        # Initial solver attempt
        solver_traj = await self.solver.initial_attempt(problem, io_spec)
        trajectories.append(solver_traj)

        # Evaluate - pass the full model response, not just extracted code
        model_response = (
            solver_traj.steps[0].model_response
            if hasattr(solver_traj.steps[0], "model_response")
            and solver_traj.steps[0].model_response
            else solver_traj.steps[0].action
        )
        result_prev = self.verifier(task, model_response)

        # Has the solver ever produced a correct solution so far?
        if result_prev.ratio >= 1.0:
            solver_ever_correct = True

        # Track previous attempts for CM prompt
        previous_attempts_list: List[Tuple[Optional[str], Optional[str]]] = []
        initial_solution = solver_traj.steps[-1].action
        initial_truncation_info = None
        if self.exclude_truncated:
            if hasattr(solver_traj.steps[-1], "model_output") and solver_traj.steps[-1].model_output:
                model_output = solver_traj.steps[-1].model_output
                if model_output.finish_reason == "length":
                    tokens_generated = model_output.completion_length
                    max_token_limit = self.max_response_length
                    initial_truncation_info = (
                        f"Incomplete response (truncated at {tokens_generated} tokens, limit: {max_token_limit})"
                    )
                    initial_solution = None
        previous_attempts_list.append((initial_solution, initial_truncation_info))

        # Early stop if already perfect on initial attempt
        if solver_ever_correct:
            metrics["solver_acc"] = 1.0  # solver produced a correct solution at least once
            metrics["cm_reward"] = cm_total_reward  # 0.0, no CM steps yet
            return Episode(
                id=uid,
                task=task,
                trajectories=trajectories,  # no CM steps; nothing to train on here
                is_correct=True,
                metrics=metrics,
            )

        # Interleave CM feedback and solver refinements
        for t in range(1, self.n_turns + 1):
            # Format test results like code_agent.py
            formatted_test_feedback = (
                format_test_results(result_prev.test_results)
                if result_prev.test_results
                else result_prev.feedback
            )

            # Get the most recent solution (from previous iteration)
            previous_solution = solver_traj.steps[-1].action
            # Check if previous solution was truncated and exclude if flag is set
            truncation_info_solver = None
            if self.exclude_truncated:
                if hasattr(solver_traj.steps[-1], "model_output") and solver_traj.steps[-1].model_output:
                    model_output = solver_traj.steps[-1].model_output
                    if model_output.finish_reason == "length":
                        tokens_generated = model_output.completion_length
                        max_token_limit = self.max_response_length
                        truncation_info_solver = (
                            f"Incomplete response (truncated at {tokens_generated} tokens, limit: {max_token_limit})"
                        )
                        previous_solution = None  # Will be handled in CM prompt building

            # Prepare previous attempts for CM (most recent last, up to n_prev_attempts)
            cm_previous_attempts = (
                previous_attempts_list[-self.n_prev_attempts:]
                if self.n_prev_attempts > 0 and len(previous_attempts_list) > 0
                else []
            )

            # CM feedback (trainable step)
            cm_traj = await self.cm.give_feedback(
                problem=problem,
                previous_solution=previous_solution,  # Keep for backward compatibility
                unit_test_feedback=formatted_test_feedback,
                turn_index=t,
                io_spec=io_spec,
                truncation_info=truncation_info_solver,  # Keep for backward compatibility
                previous_attempts=(
                    cm_previous_attempts
                    if self.n_prev_attempts > 0 and len(cm_previous_attempts) > 0
                    else None
                ),
            )
            trajectories.append(cm_traj)

            # Solver refines using CM advice
            cm_feedback = cm_traj.steps[-1].action
            # Check if CM feedback was truncated and exclude if flag is set
            truncation_info_cm = None
            if self.exclude_truncated:
                if hasattr(cm_traj.steps[-1], "model_output") and cm_traj.steps[-1].model_output:
                    model_output = cm_traj.steps[-1].model_output
                    if model_output.finish_reason == "length":
                        tokens_generated = model_output.completion_length
                        max_token_limit = self.max_response_length
                        truncation_info_cm = (
                            f"Incomplete response (truncated at {tokens_generated} tokens, limit: {max_token_limit})"
                        )
                        cm_feedback = None  # Will be handled in Solver prompt building

            solver_traj_next = await self.solver.refine_with_feedback(
                problem=problem,
                previous_solution=previous_solution,
                unit_test_feedback=formatted_test_feedback,
                cm_feedback=cm_feedback,
                io_spec=io_spec,
                truncation_info=truncation_info_cm,  # Pass truncation info if available
            )
            trajectories.append(solver_traj_next)

            # Evaluate the refined program - pass the full model response, not just extracted code
            model_response = (
                solver_traj_next.steps[-1].model_response
                if hasattr(solver_traj_next.steps[-1], "model_response")
                and solver_traj_next.steps[-1].model_response
                else solver_traj_next.steps[-1].action
            )
            result_next = self.verifier(task, model_response)

            # Reward: delta pass ratio (after CM vs before CM)
            # Only reward CM if solver wasn't already correct before CM's feedback
            if result_prev.ratio >= 1.0:
                delta = 0.0  # CM shouldn't be rewarded if solver was already correct
            else:
                delta = result_next.ratio - result_prev.ratio
            cm_traj.steps[-1].reward = float(delta)
            cm_total_reward += float(delta)

            # Update solver-ever-correct flag
            if result_next.ratio >= 1.0:
                solver_ever_correct = True

            # Update rolling state
            solver_traj = solver_traj_next
            result_prev = result_next

            # Add the new solution attempt to the history (for next turn)
            new_solution = solver_traj_next.steps[-1].action
            new_truncation_info = None
            if self.exclude_truncated:
                if hasattr(solver_traj_next.steps[-1], "model_output") and solver_traj_next.steps[-1].model_output:
                    model_output = solver_traj_next.steps[-1].model_output
                    if model_output.finish_reason == "length":
                        tokens_generated = model_output.completion_length
                        max_token_limit = self.max_response_length
                        new_truncation_info = (
                            f"Incomplete response (truncated at {tokens_generated} tokens, limit: {max_token_limit})"
                        )
                        new_solution = None
            previous_attempts_list.append((new_solution, new_truncation_info))
            # Keep only the last n_prev_attempts
            if len(previous_attempts_list) > self.n_prev_attempts:
                previous_attempts_list.pop(0)

            # Optional early stop on full pass
            if solver_ever_correct:
                break

        # Final metrics: only solver_acc and cm_reward
        metrics["solver_acc"] = 1.0 if solver_ever_correct else 0.0
        metrics["cm_reward"] = cm_total_reward

        return Episode(
            id=uid,
            task=task,
            trajectories=trajectories,
            is_correct=solver_ever_correct,
            metrics=metrics,
        )
