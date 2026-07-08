#!/usr/bin/env python3
"""
Prepare an LCB-style "BugBench" dataset by *generating*:
  - a reference solution that passes unit tests (or none), and
  - a buggy solution with a subtle bug that fails unit tests (or none),
for each example in DeepCoder's LiveCodeBench subset.

This script:
  1) loads `agentica-org/DeepCoder-Preview-Dataset` (default subset=lcbv5),
  2) builds an LCB-formatted prompt via `fetch_live_code_bench_system_prompt`,
  3) samples K reference solutions from a strong frontier model and keeps the first that passes,
  4) samples K buggy solutions (conditioned on the passing reference) and keeps the first that fails
     *without* compilation/runtime errors (i.e., should "run but be wrong"),
  5) registers the resulting rows via `DatasetRegistry`.

Output keys (per row):
  - question
  - reference_solution  (```python fenced``` or None)
  - buggy_solution      (```python fenced``` or None)
  - ground_truth        (JSON string; LCB runner format)
  - data_source         ("livecodebench")
  - uid
  - index
  - starter_code
  - metadata
  - (debug fields)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

from examples.bugs.generator_flow import check_bug_validity
from examples.bugs.prompts import _build_bug_generator_prompt
from rllm.data.dataset import DatasetRegistry
from rllm.data.utils import fetch_live_code_bench_system_prompt
from rllm.engine import OpenAIEngine
from rllm.rewards.reward_fn import code_reward_fn


_FENCE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code_maybe_fenced(text: str) -> str:
    if text is None:
        return ""
    m = _FENCE_RE.findall(str(text))
    if m:
        return (m[-1] or "").strip()
    return str(text).strip()


def _to_fenced_python(code_or_text: str) -> str:
    s = (code_or_text or "").strip("\n")
    if s.startswith("```"):
        return s
    return f"```python\n{s}\n```"


def _normalize_tests(tests_raw: Any, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Normalize DeepCoder tests into LCB runner format: list[dict{input, output, testtype, metadata}].
    """
    tests = tests_raw
    if isinstance(tests, str):
        tests = json.loads(tests)

    # TACO-like dict format -> list
    if isinstance(tests, dict) and "inputs" in tests and "outputs" in tests:
        normalized: List[Dict[str, Any]] = []
        for input_val, output_val in zip(tests["inputs"], tests["outputs"]):
            normalized.append({"input": input_val, "output": output_val, "testtype": "stdin_stdout"})
        tests = normalized

    if not isinstance(tests, list):
        tests = [tests] if tests else []

    for t in tests:
        if not isinstance(t, dict):
            continue
        if t.get("testtype") == "functional" and metadata.get("func_name") is not None:
            t["metadata"] = {"func_name": str(metadata["func_name"])}
        else:
            t["metadata"] = {"func_name": None}

    return tests


def _reward_livecodebench(ground_truth_json: str, code_or_text: str):
    """
    Evaluate a model output against LCB tests using the repo's canonical runner.
    """
    task_info = {"data_source": "livecodebench", "ground_truth": ground_truth_json}
    return code_reward_fn(task_info=task_info, action=_to_fenced_python(code_or_text))


async def _quiet_model_call(engine: OpenAIEngine, messages: List[Dict[str, str]], **kwargs) -> str:
    """
    Suppress noisy stdout from OpenAIEngine (it prints content/reasoning by default).
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        out = await engine.get_model_response(messages, **kwargs)
    return out.content or out.text or ""


async def _generate_reference_solution(
    *,
    engine: OpenAIEngine,
    question: str,
    ground_truth_json: str,
    k: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_completion_tokens: int,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Sample up to k solutions; return the first passing (fenced) or None.
    """
    debug: Dict[str, Any] = {"attempts": 0, "passed_at": None, "last_meta": None}
    for attempt in range(1, int(k) + 1):
        debug["attempts"] = attempt
        messages = [{"role": "user", "content": question}]
        token_kwargs: Dict[str, Any]
        if int(max_completion_tokens) > 0:
            token_kwargs = {"max_completion_tokens": int(max_completion_tokens)}
        else:
            token_kwargs = {"max_tokens": int(max_tokens)}
        raw = await _quiet_model_call(
            engine,
            messages,
            temperature=float(temperature),
            top_p=float(top_p),
            **token_kwargs,
        )
        code = _extract_code_maybe_fenced(raw)
        if not code.strip():
            continue
        ro = _reward_livecodebench(ground_truth_json, code)
        debug["last_meta"] = ro.metadata or {}
        if bool(ro.is_correct):
            debug["passed_at"] = attempt
            return _to_fenced_python(code), debug
    return None, debug


async def _generate_buggy_solution(
    *,
    engine: OpenAIEngine,
    problem: str,
    reference_solution_fenced: str,
    ground_truth_json: str,
    k: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_completion_tokens: int,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Sample up to k buggy solutions; return the first that fails tests without compile/runtime errors.
    """
    debug: Dict[str, Any] = {
        "attempts": 0,
        "bug_valid_at": None,
        "last_meta": None,
        "last_has_compile_error": None,
    }

    prompt = _build_bug_generator_prompt(problem=problem, correct_code=reference_solution_fenced)
    messages = [{"role": "user", "content": prompt}]

    for attempt in range(1, int(k) + 1):
        debug["attempts"] = attempt
        token_kwargs: Dict[str, Any]
        if int(max_completion_tokens) > 0:
            token_kwargs = {"max_completion_tokens": int(max_completion_tokens)}
        else:
            token_kwargs = {"max_tokens": int(max_tokens)}
        raw = await _quiet_model_call(
            engine,
            messages,
            temperature=float(temperature),
            top_p=float(top_p),
            **token_kwargs,
        )
        code = _extract_code_maybe_fenced(raw)
        if not code.strip():
            continue
        ro = _reward_livecodebench(ground_truth_json, code)
        meta = ro.metadata or {}
        debug["last_meta"] = meta
        bug_valid, has_compile_error = check_bug_validity(bug_meta=meta, bug_reward_output=ro, compile_errors_invalid=True)
        debug["last_has_compile_error"] = bool(has_compile_error)
        if bool(bug_valid) and (not bool(ro.is_correct)):
            debug["bug_valid_at"] = attempt
            return _to_fenced_python(code), debug
    return None, debug


async def main_async() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="agentica-org/DeepCoder-Preview-Dataset")
    ap.add_argument("--subset", type=str, default="lcbv5")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")

    ap.add_argument("--model", type=str, default="gpt-5.2")
    ap.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", ""))

    ap.add_argument("--k_ref", type=int, default=5, help="Reference solution samples per example")
    ap.add_argument("--k_bug", type=int, default=5, help="Buggy solution samples per example (after ref passes)")

    ap.add_argument("--temperature_ref", type=float, default=0.6)
    ap.add_argument("--top_p_ref", type=float, default=0.95)
    ap.add_argument("--temperature_bug", type=float, default=0.7)
    ap.add_argument("--top_p_bug", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument(
        "--max_completion_tokens",
        type=int,
        default=0,
        help="If >0, use this instead of max_tokens (useful for some reasoning/frontier models).",
    )

    ap.add_argument("--n_parallel", type=int, default=4, help="Parallel examples to process (be mindful of rate limits)")
    ap.add_argument("--out_name", type=str, default="lcb_bugbench")
    ap.add_argument("--out_split", type=str, default="test")
    args = ap.parse_args()

    if (not args.api_key) and ("api.openai.com" in str(args.base_url)):
        raise ValueError(
            "Missing OPENAI_API_KEY (or --api_key). "
            "Set OPENAI_API_KEY for OpenAI-hosted models, or pass --base_url for a local/OpenAI-compatible endpoint."
        )

    ds = load_dataset(args.dataset, name=args.subset, split=args.split)
    if args.limit:
        ds = ds.select(range(min(int(args.limit), len(ds))))

    print(
        f"Loaded {len(ds)} examples from {args.dataset} name={args.subset} split={args.split} | "
        f"k_ref={args.k_ref}, k_bug={args.k_bug}, n_parallel={args.n_parallel} | model={args.model}"
    )

    engine = OpenAIEngine(
        model=args.model,
        tokenizer=None,
        max_prompt_length=8192,
        max_response_length=int(args.max_tokens),
        base_url=args.base_url,
        api_key=args.api_key,
        sampling_params={},
        api_retries=3,
    )

    sem = asyncio.Semaphore(int(args.n_parallel))

    out_rows: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "ref_found": 0,
        "bug_found": 0,
        "ref_missing": 0,
        "bug_missing": 0,
    }

    async def _process_one(idx: int, ex: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            starter_code = ex.get("starter_code", "") or ""
            problem = ex.get("problem", "") or ""
            metadata = ex.get("metadata", {}) or {}

            tests = _normalize_tests(ex.get("tests"), metadata)
            ground_truth_json = json.dumps(tests)

            question = fetch_live_code_bench_system_prompt(problem, starter_code if starter_code else None)
            print(f"Question: {question}")

            reference_solution, ref_debug = await _generate_reference_solution(
                engine=engine,
                question=question,
                ground_truth_json=ground_truth_json,
                k=int(args.k_ref),
                temperature=float(args.temperature_ref),
                top_p=float(args.top_p_ref),
                max_tokens=int(args.max_tokens),
                max_completion_tokens=int(args.max_completion_tokens),
            )
            print(f"Reference solution: {reference_solution}")

            buggy_solution: Optional[str] = None
            bug_debug: Dict[str, Any] = {"skipped": True, "reason": "no_reference_solution"}
            if reference_solution is not None:
                buggy_solution, bug_debug = await _generate_buggy_solution(
                    engine=engine,
                    problem=problem,
                    reference_solution_fenced=reference_solution,
                    ground_truth_json=ground_truth_json,
                    k=int(args.k_bug),
                    temperature=float(args.temperature_bug),
                    top_p=float(args.top_p_bug),
                    max_tokens=int(args.max_tokens),
                    max_completion_tokens=int(args.max_completion_tokens),
                )
            print(f"Buggy solution: {buggy_solution}")

            uid = ex.get("uid") or f"deepcoder_{args.subset}_{args.split}_{idx}"
            return {
                "question": question,
                "reference_solution": reference_solution,
                "buggy_solution": buggy_solution,
                "ground_truth": ground_truth_json,
                "data_source": "livecodebench",
                "uid": str(uid),
                "index": int(idx),
                "starter_code": starter_code,
                "metadata": {"func_name": metadata.get("func_name", None), "deepcoder_subset": args.subset},
                # Debug fields (keep small)
                "problem": problem,
                "ref_debug": ref_debug,
                "bug_debug": bug_debug,
            }

    tasks = [asyncio.create_task(_process_one(i, ex)) for i, ex in enumerate(ds)]
    for fut in asyncio.as_completed(tasks):
        row = await fut
        out_rows.append(row)
        stats["total"] += 1
        if row.get("reference_solution") is not None:
            stats["ref_found"] += 1
        else:
            stats["ref_missing"] += 1
        if row.get("buggy_solution") is not None:
            stats["bug_found"] += 1
        else:
            stats["bug_missing"] += 1

        if stats["total"] % 10 == 0:
            print(
                f"processed={stats['total']} | "
                f"ref_found={stats['ref_found']} | bug_found={stats['bug_found']} | "
                f"ref_missing={stats['ref_missing']} | bug_missing={stats['bug_missing']}"
            )

    registered = DatasetRegistry.register_dataset(args.out_name, out_rows, args.out_split)
    print(f"Registered: {args.out_name}/{args.out_split}")
    print(f"  path: {registered.get_data_path()}")
    print(f"  total_written: {len(out_rows)}")
    print(f"  ref_found: {stats['ref_found']}  | ref_missing: {stats['ref_missing']}")
    print(f"  bug_found: {stats['bug_found']}  | bug_missing: {stats['bug_missing']}")
    if out_rows:
        sample = out_rows[0]
        for k in ["uid", "reference_solution", "buggy_solution"]:
            v = sample.get(k)
            if isinstance(v, str) and len(v) > 600:
                v = v[:600] + "..."
            print(f"\n=== {k} ===\n{v}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()