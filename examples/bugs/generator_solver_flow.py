from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor

from rllm.agents.agent import Episode, Step, Trajectory
from rllm.engine import ModelOutput, RolloutEngine
from rllm.rewards.reward_fn import RewardFunction
from rllm.rewards.reward_types import RewardOutput
from rllm.workflows.workflow import Workflow

from examples.bugs.prompts import (
    _build_bug_generator_prompt,
    _build_bug_fixer_prompt,
    _build_code_generation_prompt,
    _extract_failed_test_output,
)


# ---------------------------
# Task helpers
# ---------------------------

def _get_problem(task: Dict[str, Any]) -> str:
    """Extract problem description, handling different dataset schemas.
    
    Supports:
    - Preprocessed format: question (LCB-formatted)
    - BugBench format: instruct_prompt, complete_prompt
    - HumanEval format: prompt
    - MBPP format: text
    - Generic: problem, description
    """
    # Check in extra_info first if present (some datasets nest fields there)
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        for key in ("question", "instruct_prompt", "complete_prompt", "prompt", "text", "problem", "description"):
            val = extra_info.get(key)
            if isinstance(val, str) and val.strip():
                return val
    
    # Check top-level task keys
    for key in ("question", "instruct_prompt", "complete_prompt", "prompt", "text", "problem", "description", "code_prompt"):
        val = task.get(key)
        if isinstance(val, str) and val.strip():
            return val
    
    return ""


def _get_reference_solution(task: Dict[str, Any]) -> str:
    """Extract reference solution, handling different dataset schemas.
    
    Supports:
    - Preprocessed format: reference_solution
    - BugBench format: canonical_solution
    - HumanEval format: canonical_solution
    - Generic: solution, code, correct_code
    """
    # Check in extra_info first
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        for key in ("reference_solution", "canonical_solution", "solution", "code", "correct_code"):
            val = extra_info.get(key)
            if isinstance(val, str) and val.strip():
                return val
    
    # Check top-level keys
    for key in ("reference_solution", "canonical_solution", "solution", "code", "correct_code"):
        val = task.get(key)
        if isinstance(val, str) and val.strip():
            return val
    
    return ""


def _get_pregenerated_bug(task: Dict[str, Any]) -> Optional[str]:
    """Extract pregenerated buggy code if present in the task.
    
    Supports various dataset schemas:
    - BugBench: buggy_solution, buggy
    - Generic: buggy_code, bug
    """
    # Check in extra_info first
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        for key in ("buggy_solution", "buggy_sampled_solution", "buggy", "buggy_code", "bug"):
            val = extra_info.get(key)
            if isinstance(val, str) and val.strip():
                return val
    
    # Check top-level keys
    for key in ("buggy_solution", "buggy_sampled_solution", "buggy", "buggy_code", "bug"):
        val = task.get(key)
        if isinstance(val, str) and val.strip():
            return val
    
    return None


def _get_data_source(task: Dict[str, Any]) -> str:
    """Infer or extract data_source for reward function routing.
    
    The reward function uses data_source to determine which test runner to use.
    BugBench format uses the "bugbench" runner (same as bigcodebench).
    """
    # Check in extra_info first
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        ds = extra_info.get("data_source")
        if isinstance(ds, str) and ds.strip():
            return ds.strip()
    
    # Check top-level
    ds = task.get("data_source")
    if isinstance(ds, str) and ds.strip():
        return ds.strip()
    
    # Infer from task structure
    # BugBench format: has entry_point, test (string), and characteristic prompt fields
    has_entry_point = bool(
        task.get("entry_point") or 
        (extra_info and extra_info.get("entry_point"))
    )
    has_bugbench_prompts = any(
        task.get(k) or (extra_info and extra_info.get(k))
        for k in ("instruct_prompt", "complete_prompt", "code_prompt")
    )
    has_string_test = isinstance(task.get("test"), str) or (
        extra_info and isinstance(extra_info.get("test"), str)
    )
    
    # BugBench/BigCodeBench: entry_point is the strongest signal
    if has_entry_point:
        return "bugbench"
    
    # BugBench format without explicit entry_point but with characteristic fields
    if has_bugbench_prompts and has_string_test:
        return "bugbench"
    
    # Metadata with func_name indicates BigCodeBench-style
    metadata = task.get("metadata") or (extra_info.get("metadata") if extra_info else None) or {}
    if isinstance(metadata, dict) and metadata.get("func_name"):
        return "bugbench"
    
    # Default to livecodebench (works for DeepCoder-style tasks)
    return "livecodebench"


def _get_entry_point(task: Dict[str, Any]) -> Optional[str]:
    """Extract entry_point for BigCodeBench/BugBench test execution."""
    # Check in extra_info first
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        ep = extra_info.get("entry_point")
        if isinstance(ep, str) and ep.strip():
            return ep.strip()
        # Also check metadata
        meta = extra_info.get("metadata", {})
        if isinstance(meta, dict):
            ep = meta.get("func_name") or meta.get("entry_point")
            if isinstance(ep, str) and ep.strip():
                return ep.strip()
    
    # Check top-level
    ep = task.get("entry_point")
    if isinstance(ep, str) and ep.strip():
        return ep.strip()
    
    # Check metadata
    meta = task.get("metadata", {})
    if isinstance(meta, dict):
        ep = meta.get("func_name") or meta.get("entry_point")
        if isinstance(ep, str) and ep.strip():
            return ep.strip()
    
    return None


def _get_ground_truth(task: Dict[str, Any]) -> Any:
    """Extract ground_truth (tests) for reward function evaluation.
    
    Supports:
    - Preprocessed: ground_truth
    - BugBench: test (string)
    - HumanEval: test (string)
    - MBPP: test_list (list of strings)
    - LiveCodeBench: ground_truth (dict with inputs/outputs)
    """
    # Check in extra_info first
    extra_info = task.get("extra_info", {})
    if isinstance(extra_info, dict):
        for key in ("ground_truth", "test", "test_list", "tests"):
            val = extra_info.get(key)
            if val is not None and val != "":
                return val
    
    # Check top-level
    for key in ("ground_truth", "test", "test_list", "tests"):
        val = task.get(key)
        if val is not None and val != "":
            return val
    
    return None


# ---------------------------
# Role wrappers
# ---------------------------

@dataclass
class BugGeneratorConfig:
    system_prompt: Optional[str] = None


@dataclass
class BugFixerConfig:
    system_prompt: Optional[str] = None
    include_failed_test_output: bool = False


class BugGenerator:
    """Lightweight wrapper around the rollout engine for the bug-generator role."""

    def __init__(self, rollout_engine: RolloutEngine, config: Optional[BugGeneratorConfig] = None):
        self.rollout_engine = rollout_engine
        self.config = config or BugGeneratorConfig()

    async def generate_bug(self, task: Dict[str, Any], uid: str) -> Trajectory:
        """Generate a buggy version of the correct solution.

        Expected task fields (after preprocessing):
          - question: problem description (string)
          - reference_solution / canonical_solution: correct code (string)
        """
        problem = _get_problem(task)
        correct_code = _get_reference_solution(task)
        if not correct_code:
            raise KeyError("Task missing reference_solution/canonical_solution required for bug generation.")

        prompt = _build_bug_generator_prompt(problem, correct_code)

        messages: List[Dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        model_output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        buggy_code = model_output.content

        chat_completions = messages + [{"role": "assistant", "content": buggy_code}]
        step = Step(
            chat_completions=chat_completions,
            action=buggy_code,
            model_output=model_output,
        )
        return Trajectory(name="bug_generator", steps=[step])


class BugFixer:
    """Lightweight wrapper around the rollout engine for the bug-fixer (solver) role."""

    def __init__(self, rollout_engine: RolloutEngine, config: Optional[BugFixerConfig] = None):
        self.rollout_engine = rollout_engine
        self.config = config or BugFixerConfig()

    async def fix_bug(
        self,
        task: Dict[str, Any],
        buggy_code: str,
        uid: str,
        failed_test_output: Optional[str] = None,
    ) -> Trajectory:
        """Try to fix the buggy code and make all tests pass."""
        problem = _get_problem(task)
        prompt = _build_bug_fixer_prompt(
            problem,
            buggy_code,
            include_failed_test_output=self.config.include_failed_test_output,
            failed_test_output=failed_test_output,
        )
        # print(f"Bug fixer prompt: {prompt}")

        messages: List[Dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        model_output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        fixed_code = model_output.content

        chat_completions = messages + [{"role": "assistant", "content": fixed_code}]
        step = Step(
            chat_completions=chat_completions,
            action=fixed_code,
            model_output=model_output,
        )
        return Trajectory(name="bug_fixer", steps=[step])

    async def generate_code(self, task: Dict[str, Any], uid: str) -> Trajectory:
        """Generate code from scratch for regular code generation task."""
        prompt = _build_code_generation_prompt(task)

        messages: List[Dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt})

        model_output: ModelOutput = await self.rollout_engine.get_model_response(messages)
        generated_code = model_output.content

        chat_completions = messages + [{"role": "assistant", "content": generated_code}]
        step = Step(
            chat_completions=chat_completions,
            action=generated_code,
            model_output=model_output,
        )
        return Trajectory(name="code_generator", steps=[step])


# ---------------------------
# Bug validity
# ---------------------------

def check_bug_validity(
    bug_meta: Dict[str, Any],
    bug_reward_output: RewardOutput,
    compile_errors_invalid: bool = True,
) -> Tuple[bool, bool]:
    """A valid bug must:
      1) Have no compilation errors (if compile_errors_invalid=True)
      2) Fail at least one unit test (passed_tests < total_tests OR all_passed=False)
    """
    total_tests = bug_meta.get("total_tests")
    passed_tests = bug_meta.get("passed_tests")
    all_passed = bug_meta.get("all_passed", False)

    test_results = bug_meta.get("test_results", [])
    has_compile_error = False

    if isinstance(test_results, list):
        for test in test_results:
            msg = str(test.get("error_message", "") or "")
            msg_l = msg.lower()
            if not msg:
                continue

            if "error during testing:" in msg_l:
                has_compile_error = True
                break

            # Heuristic compile-ish patterns (exclude "wrong answer" which is a legit failing test).
            if "wrong answer" not in msg_l:
                compile_patterns = [
                    "syntax", "syntaxerror", "compilation", "compile error",
                    "cannot compile", "indentation", "invalid syntax",
                    "unexpected", "eof", "unterminated", "was never closed",
                    "nameerror", "typeerror", "attributeerror", "import error",
                    "module not found", "indentationerror",
                ]
                if any(p in msg_l for p in compile_patterns):
                    has_compile_error = True
                    break

    if compile_errors_invalid and has_compile_error:
        bug_valid = False
    elif total_tests is not None and passed_tests is not None and total_tests > 0:
        bug_valid = passed_tests < total_tests
    elif all_passed is False:
        bug_valid = True
    else:
        bug_valid = not bug_reward_output.is_correct
        if compile_errors_invalid:
            bug_valid = bug_valid and not has_compile_error

    return bug_valid, has_compile_error


# ---------------------------
# SSR-style generator reward shaping
# ---------------------------

def _shaped_generator_reward_from_solve_rate(
    *,
    bug_valid: bool,
    solve_rate: float,
    mode: str,
    band_low: float,
    band_high: float,
    alpha_extreme: float,
    invalid_bug_reward: float,
) -> float:
    """SSR-like shaping: reward 'frontier' examples and penalize degeneracy.

    Modes:
      - "binary": old behavior: reward iff (bug_valid and solve_rate < 1.0)
      - "band":   +1 if solve_rate in [band_low, band_high],
                  -alpha if solve_rate in {0,1}, else 0
      - "smooth": peak in the middle of the band, 0 outside, -alpha at {0,1}

    Notes:
      - solve_rate in [0,1], computed from K solver attempts.
      - Penalizing solve_rate==0 prevents "unsolvable" bugs dominating.
      - Penalizing solve_rate==1 prevents "too easy" / no-op bugs dominating.
    """
    mode = (mode or "band").lower().strip()
    solve_rate = max(0.0, min(1.0, float(solve_rate)))

    if not bug_valid:
        return float(invalid_bug_reward)

    # Extremes (degenerate) get explicit penalty.
    if solve_rate <= 0.0 or solve_rate >= 1.0:
        return float(-alpha_extreme)

    if mode == "binary":
        # old-ish: reward if not trivially solvable by everyone
        return 1.0 if solve_rate < 1.0 else 0.0

    band_low = float(band_low)
    band_high = float(band_high)
    if band_low > band_high:
        band_low, band_high = band_high, band_low

    if mode == "band":
        return 1.0 if (band_low <= solve_rate <= band_high) else 0.0

    if mode == "smooth":
        # Piecewise linear bump: 0 outside band, 1 at band midpoint.
        if solve_rate < band_low or solve_rate > band_high:
            return 0.0
        mid = 0.5 * (band_low + band_high)
        half = max(1e-8, 0.5 * (band_high - band_low))
        # 1 at mid, 0 at edges
        return float(max(0.0, 1.0 - abs(solve_rate - mid) / half))

    # Fallback
    return 1.0 if (band_low <= solve_rate <= band_high) else 0.0


# ---------------------------
# Workflow
# ---------------------------

class GeneratorSolverWorkflow(Workflow):
    """Train-time: generator creates bug -> solver fixes it (K attempts for solve-rate).
    Validation-time (BugBench style): if task contains a pre-generated bug
    (buggy_solution/buggy/buggy_code), skip generation and evaluate solver on that held-out bug.
    """

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        executor: ThreadPoolExecutor,
        reward_function: RewardFunction,
        generator_system_prompt: Optional[str] = None,
        solver_system_prompt: Optional[str] = None,
        evaluate_codegen: bool = True,

        # Validation behavior
        use_pregenerated_bugs_in_validation: bool = True,

        # Training behavior: optionally use human/pregenerated bugs if present on the task.
        # This is useful when you *mix in* a separate bug dataset into the training set.
        use_pregenerated_bugs_in_training: bool = False,
        pregenerated_bug_train_probability: float = 1.0,

        # Defines what Episode.is_correct means (and thus val/pass@k):
        # - "bugfix": success iff (bug_valid and solver_pass_any)
        # - "codegen": success iff solver_codegen_pass (validation only; falls back to bugfix on train)
        episode_success_mode: str = "bugfix",

        # NEW: solve-rate evaluation knobs
        solver_attempts_train: int = 8,
        solver_attempts_val: int = 1,

        # NEW: generator reward shaping knobs (SSR-like)
        generator_reward_mode: str = "band",  # "band" | "smooth" | "binary"
        solve_rate_band_low: float = 0.05,
        solve_rate_band_high: float = 0.25,
        gen_alpha_extreme: float = 0.2,        # penalty when solve_rate in {0,1}
        gen_invalid_bug_reward: float = -1.0,  # penalty for invalid bug

        # NEW: solver reward style
        solver_reward_pm1: bool = False,       # False => {0,1}, True => {-1,+1}

        # Include failed test output in solver prompts
        include_failed_test_output: bool = True,

        **kwargs,
    ):
        super().__init__(rollout_engine=rollout_engine, executor=executor, **kwargs)
        self.reward_function = reward_function
        self.generator = BugGenerator(rollout_engine, BugGeneratorConfig(system_prompt=generator_system_prompt))
        self.solver = BugFixer(
            rollout_engine,
            BugFixerConfig(
                system_prompt=solver_system_prompt,
                include_failed_test_output=bool(include_failed_test_output),
            ),
        )

        self.evaluate_codegen = bool(evaluate_codegen)
        self.use_pregenerated_bugs_in_validation = bool(use_pregenerated_bugs_in_validation)
        self.use_pregenerated_bugs_in_training = bool(use_pregenerated_bugs_in_training)
        self.pregenerated_bug_train_probability = float(pregenerated_bug_train_probability)
        self.episode_success_mode = str(episode_success_mode).lower().strip()

        self.solver_attempts_train = max(1, int(solver_attempts_train))
        self.solver_attempts_val = max(1, int(solver_attempts_val))

        self.generator_reward_mode = str(generator_reward_mode)
        self.solve_rate_band_low = float(solve_rate_band_low)
        self.solve_rate_band_high = float(solve_rate_band_high)
        self.gen_alpha_extreme = float(gen_alpha_extreme)
        self.gen_invalid_bug_reward = float(gen_invalid_bug_reward)

        self.solver_reward_pm1 = bool(solver_reward_pm1)

    def _normalize_task_info(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize task into a format the reward function expects.
        
        The reward function (RewardCodeFn) expects:
        - data_source: str (e.g., "livecodebench", "bigcodebench", "bugbench")
        - ground_truth: test cases (format depends on data_source)
        - entry_point: str (optional, required for bigcodebench/bugbench)
        
        This method handles tasks from different datasets with varying schemas.
        """
        # Start with extra_info if present, otherwise use task itself
        base_info = task.get("extra_info", task)
        
        # Build normalized task_info
        task_info = dict(base_info) if isinstance(base_info, dict) else {}
        
        # Ensure ground_truth is set
        if "ground_truth" not in task_info or task_info["ground_truth"] is None:
            gt = _get_ground_truth(task)
            if gt is not None:
                task_info["ground_truth"] = gt
        
        # Ensure data_source is set (reward function uses this for routing)
        if "data_source" not in task_info or not task_info["data_source"]:
            task_info["data_source"] = _get_data_source(task)
        
        # Ensure entry_point is set if available (needed for bigcodebench/bugbench)
        if "entry_point" not in task_info or not task_info["entry_point"]:
            ep = _get_entry_point(task)
            if ep:
                task_info["entry_point"] = ep
        
        return task_info

    def _set_episode_is_correct(
        self,
        episode: Episode,
        *,
        is_validation: bool,
        bug_valid: bool,
        solver_pass_any: bool,
        codegen_pass: bool,
    ) -> None:
        mode = self.episode_success_mode
        if mode == "codegen" and is_validation:
            episode.is_correct = bool(codegen_pass)
        elif is_validation:
            # For bugfix validation, count as correct if solver fixed the bug (ignore bug_valid).
            # This matches fixer_flow.py behavior and avoids penalizing for compile-error bugs.
            episode.is_correct = bool(solver_pass_any)
        else:
            # For training, require bug_valid to avoid rewarding trivial/broken bugs.
            episode.is_correct = bool(bug_valid and solver_pass_any)

    async def run(self, task: Dict[str, Any], uid: str, **kwargs) -> Episode:
        self.reset(task, uid)

        is_validation = bool(getattr(self.rollout_engine, "validate", False))
        task_info = self._normalize_task_info(task)

        pregenerated_bug: Optional[str] = None
        allow_pregenerated = (is_validation and self.use_pregenerated_bugs_in_validation) or (
            (not is_validation) and self.use_pregenerated_bugs_in_training
        )
        if allow_pregenerated:
            cand = _get_pregenerated_bug(task)
            if cand is not None:
                if is_validation:
                    pregenerated_bug = cand
                else:
                    p = max(0.0, min(1.0, float(self.pregenerated_bug_train_probability)))
                    if p >= 1.0:
                        pregenerated_bug = cand
                    elif p <= 0.0:
                        pregenerated_bug = None
                    else:
                        # Stable deterministic sampling per-episode (avoid global RNG drift).
                        seed = int(hashlib.md5(uid.encode("utf-8")).hexdigest(), 16) % (2**32)
                        if random.Random(seed).random() < p:
                            pregenerated_bug = cand

        # ---------------------------
        # BUG SOURCE
        # ---------------------------
        bug_traj: Optional[Trajectory] = None
        bug_step: Optional[Step] = None

        if pregenerated_bug is None:
            bug_traj = await self.generator.generate_bug(task, uid)
            bug_step = bug_traj.steps[0]
            buggy_code = bug_step.action
        else:
            buggy_code = pregenerated_bug

        # ---------------------------
        # BUG VALIDITY (via reward_fn)
        # ---------------------------
        try:
            bug_reward_output = self.reward_function(task_info=task_info, action=buggy_code)
        except Exception as e:
            bug_reward_output = RewardOutput(
                reward=0.0,
                is_correct=False,
                metadata={"error": f"bug reward error: {e}"},
            )

        bug_meta = bug_reward_output.metadata or {}
        bug_valid, has_compile_error = check_bug_validity(
            bug_meta=bug_meta,
            bug_reward_output=bug_reward_output,
            compile_errors_invalid=True,
        )
        total_tests = bug_meta.get("total_tests")
        passed_tests = bug_meta.get("passed_tests")

        # Extract failed test output for solver prompt (if enabled)
        failed_test_output: Optional[str] = None
        if self.solver.config.include_failed_test_output:
            failed_test_output = _extract_failed_test_output(bug_meta)

        # ---------------------------
        # SOLVER FIX (K attempts -> solve_rate)
        # ---------------------------
        solver_attempts = self.solver_attempts_val if is_validation else self.solver_attempts_train

        solver_trajs: List[Trajectory] = []
        solver_passes: List[bool] = []

        for k in range(solver_attempts):
            t = await self.solver.fix_bug(task, buggy_code, f"{uid}_solve{k}", failed_test_output=failed_test_output)
            # Ensure unique names (useful for debugging/logging)
            t.name = f"bug_fixer_{k}"
            solver_trajs.append(t)

            fixed_code = t.steps[0].action
            try:
                out = self.reward_function(task_info=task_info, action=fixed_code)
                sp = bool(out.is_correct)
            except Exception:
                sp = False
            solver_passes.append(sp)

        num_pass = int(sum(1 for p in solver_passes if p))
        solve_rate = float(num_pass) / float(solver_attempts)
        solver_pass_any = bool(num_pass > 0)
        solver_pass_all = bool(num_pass == solver_attempts)

        # Assign per-attempt solver rewards (conditioned on bug_valid!)
        for k, traj in enumerate(solver_trajs):
            sp = solver_passes[k]
            if not bug_valid:
                r = 0.0 if not self.solver_reward_pm1 else -1.0
            else:
                if self.solver_reward_pm1:
                    r = 1.0 if sp else -1.0
                else:
                    r = 1.0 if sp else 0.0
            traj.steps[0].reward = float(r)

        # ---------------------------
        # OPTIONAL CODEGEN EVAL (VAL ONLY)
        # ---------------------------
        codegen_traj: Optional[Trajectory] = None
        codegen_pass = False
        if self.evaluate_codegen and is_validation:
            codegen_traj = await self.solver.generate_code(task, uid)
            codegen_step = codegen_traj.steps[0]
            generated_code = codegen_step.action
            try:
                codegen_reward_output = self.reward_function(task_info=task_info, action=generated_code)
                codegen_pass = bool(codegen_reward_output.is_correct)
            except Exception:
                codegen_pass = False
            # No training reward for codegen eval
            codegen_step.reward = 0.0

        # ---------------------------
        # ASSIGN GENERATOR RL REWARD (TRAINING SIGNAL)
        # ---------------------------
        if pregenerated_bug is not None:
            # No generator step happened, so there's no generator RL signal to assign.
            generator_reward = 0.0
        else:
            generator_reward = _shaped_generator_reward_from_solve_rate(
                bug_valid=bug_valid,
                solve_rate=solve_rate,
                mode=self.generator_reward_mode,
                band_low=self.solve_rate_band_low,
                band_high=self.solve_rate_band_high,
                alpha_extreme=self.gen_alpha_extreme,
                invalid_bug_reward=self.gen_invalid_bug_reward,
            )

        if bug_step is not None:
            bug_step.reward = float(generator_reward)

        # ---------------------------
        # BUILD EPISODE
        # ---------------------------
        trajectories: List[Trajectory] = []
        if bug_traj is not None:
            trajectories.append(bug_traj)
        trajectories.extend(solver_trajs)
        if codegen_traj is not None:
            trajectories.append(codegen_traj)

        metrics: Dict[str, Any] = {"solver_solve_rate": float(solve_rate)}
        if self.evaluate_codegen:
            metrics["solver_codegen_pass"] = float(codegen_pass)
        if not is_validation: # Training metrics
            metrics["bug_valid"] = float(bug_valid)
            metrics["generator_reward"] = float(generator_reward)

        episode = Episode(
            id=uid,
            task=task,
            trajectories=trajectories,
            is_correct=False,  # set below
            metrics=metrics,
        )

        self._set_episode_is_correct(
            episode,
            is_validation=is_validation,
            bug_valid=bug_valid,
            solver_pass_any=solver_pass_any,
            codegen_pass=codegen_pass,
        )

        self.assign_episode_correctness(episode)
        return episode

    def assign_episode_correctness(self, episode: Episode) -> None:
        # We set is_correct explicitly in _set_episode_is_correct.
        return
