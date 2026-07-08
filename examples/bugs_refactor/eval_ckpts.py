#!/usr/bin/env python3
"""
eval_ckpts.py (local-only, hardened vLLM startup)

Assumes merged HF checkpoints already exist.

For each ckpt under a parent directory (e.g. global_step_*/actor_merged):
  1) start vLLM OpenAI server for that ckpt
  2) run run_generator_fixer_flow.py to evaluate on pregenerated bugs
     using multi-dataset mode: --val_datasets <spec1> <spec2> ...
  3) stop server
  4) write per-step logs/results + a summary.json

Example:
python scripts/eval_ckpts.py \
  --parent_ckpt_dir ~/rllm/checkpoints/...-merged \
  --ckpt_subdir actor_merged \
  --outdir ./eval_outputs/pregen_eval \
  --run_generator_fixer_flow_py examples/bugs_refactor/run_generator_fixer_flow.py \
  --val_datasets "bugbench_human:test_small bigcodebench:test_small" \
  --n_tasks 256 --n_parallel 32 \
  --tp 1 --dp 1 --max_model_len 16384 --gpu_mem_util 0.90 \
  --fixer_attempts_val 1 \
  --temperature 0.0 --top_p 1.0 \
  --extra_flow_args "--include_failed_test_output" \
  --auto_port \
  --start_step 100 --end_step 500

Notes:
- It does NOT have any built-in “up to 90 steps” cap. It will find all matching global_step_* dirs.
- New: --start_step/--end_step (inclusive) as a convenience for range evaluation.
- New: --dp (data parallel size) for vLLM server startup.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


# -----------------------------
# Utilities
# -----------------------------

def extract_step(path: str) -> int:
    m = re.search(r"(global_step|step)[\-_]?(\d+)", path)
    return int(m.group(2)) if m else 0


def find_ckpts(parent_ckpt_dir: str, ckpt_subdir: str) -> List[str]:
    parent = os.path.abspath(parent_ckpt_dir)
    pat = os.path.join(parent, "global_step_*", ckpt_subdir)
    ckpts = sorted(glob.glob(pat))

    if not ckpts:
        pat2 = os.path.join(parent, "*", ckpt_subdir)
        ckpts = sorted(glob.glob(pat2))

    if not ckpts:
        raise FileNotFoundError(f"No checkpoints matched patterns:\n  {pat}\n  {pat2}")

    return sorted(ckpts, key=extract_step)


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def is_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def find_free_port(host: str = "127.0.0.1", start_port: int = 30000, max_tries: int = 200) -> int:
    """
    Find a free TCP port on host, starting at start_port.
    """
    port = start_port
    for _ in range(max_tries):
        if not is_port_open(host, port):
            return port
        port += 1
    raise RuntimeError(f"Could not find a free port in [{start_port}, {start_port + max_tries})")


def kill_process_tree(p: subprocess.Popen, grace_s: float = 10.0) -> None:
    if p.poll() is not None:
        return

    # Try SIGINT first (graceful)
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGINT)
    except Exception:
        try:
            p.send_signal(signal.SIGINT)
        except Exception:
            pass

    t0 = time.time()
    while time.time() - t0 < grace_s:
        if p.poll() is not None:
            return
        time.sleep(0.25)

    # Then SIGTERM
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass

    t0 = time.time()
    while time.time() - t0 < 5.0:
        if p.poll() is not None:
            return
        time.sleep(0.25)

    # Finally SIGKILL
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def find_repo_root(start: str) -> str:
    """
    Walk upward to find a directory that looks like the repo root,
    i.e., contains 'examples/'.
    """
    cur = os.path.abspath(start)
    for _ in range(10):
        if os.path.isdir(os.path.join(cur, "examples")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    raise RuntimeError(
        "Could not find repo root (a directory containing 'examples/'). "
        "Run from inside the repo or adjust find_repo_root()."
    )


def env_with_repo_on_pythonpath(repo_root: str) -> dict:
    """
    Match the second script: add both repo root and repo_root/verl to PYTHONPATH.
    """
    env = os.environ.copy()
    old = env.get("PYTHONPATH", "")
    verl_dir = os.path.join(repo_root, "verl")
    paths = [repo_root]
    if os.path.isdir(verl_dir):
        paths.append(verl_dir)
    new_path = os.pathsep.join(paths)
    env["PYTHONPATH"] = new_path + (os.pathsep + old if old else "")
    return env


# -----------------------------
# vLLM server management
# -----------------------------

@dataclass
class VLLMServerConfig:
    host: str = "127.0.0.1"
    port: int = 30000
    tp: int = 1
    dp: int = 1
    max_model_len: int = 8192
    gpu_mem_util: float = 0.90
    trust_remote_code: bool = True
    dtype: str = "auto"
    enforce_eager: bool = False
    extra_args: str = ""  # raw string appended to vLLM server cmd


READY_PATTERNS = (
    "Uvicorn running on",
    "Application startup complete",
    "Started server process",
)
FAIL_PATTERNS = (
    "Address already in use",
    "CUDA out of memory",
    "OutOfMemoryError",
    "RuntimeError: CUDA error",
    "Killed",
    "Traceback (most recent call last)",
)


def start_vllm_server(model_path: str, cfg: VLLMServerConfig, log_path: str) -> Tuple[subprocess.Popen, object]:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", cfg.host,
        "--port", str(cfg.port),
        "--tensor-parallel-size", str(cfg.tp),
        "--data-parallel-size", str(cfg.dp),
        "--max-model-len", str(cfg.max_model_len),
        "--gpu-memory-utilization", str(cfg.gpu_mem_util),
        "--dtype", cfg.dtype,
    ]
    if cfg.trust_remote_code:
        cmd.append("--trust-remote-code")
    if cfg.enforce_eager:
        cmd.append("--enforce-eager")
    if cfg.extra_args.strip():
        cmd.extend(shlex.split(cfg.extra_args.strip()))

    ensure_dir(os.path.dirname(log_path))
    lf = open(log_path, "w", buffering=1)  # line-buffered for readiness checks

    p = subprocess.Popen(
        cmd,
        stdout=lf,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        preexec_fn=os.setsid,
    )
    return p, lf


def _tail_contains(path: str, needles: Tuple[str, ...], max_bytes: int = 200_000) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes), os.SEEK_SET)
            txt = f.read().decode("utf-8", errors="ignore")
        return any(n in txt for n in needles)
    except Exception:
        return False


def wait_vllm_ready(host: str, port: int, log_path: str, proc: subprocess.Popen, timeout_s: float) -> None:
    """
    Wait until:
      - port is open
      - AND log indicates server startup
    Also bail early if logs show failure patterns or the proc exits.
    """
    t0 = time.time()
    port_open = False

    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM process exited early (rc={proc.returncode}). See log: {log_path}")

        if _tail_contains(log_path, FAIL_PATTERNS):
            raise RuntimeError(f"vLLM server log indicates failure. See log: {log_path}")

        if not port_open:
            port_open = is_port_open(host, port)

        if port_open and _tail_contains(log_path, READY_PATTERNS):
            return

        time.sleep(0.25)

    raise RuntimeError(
        f"vLLM server not ready after {timeout_s}s "
        f"(port_open={port_open}). See log: {log_path}"
    )


# -----------------------------
# run_generator_fixer_flow runner
# -----------------------------

def parse_val_datasets(val_datasets_str: str) -> List[str]:
    s = (val_datasets_str or "").strip()
    if not s:
        return []
    return shlex.split(s)


def build_flow_cmd(
    *,
    flow_py: str,
    model_path: str,
    base_url: str,
    out_dir: str,
    val_datasets: List[str],
    dataset: Optional[str],
    split: str,
    n_tasks: int,
    n_parallel: int,
    n_repeats: int,
    temperature: float,
    top_p: float,
    fixer_attempts_val: int,
    include_failed_test_output: bool,
    extra_flow_args: str,
    save_results: bool,
    print_samples: int,
    eval_pregenerated_only: bool,
) -> List[str]:
    cmd = [
        sys.executable, flow_py,
        "--n_tasks", str(n_tasks),
        "--n_repeats", str(n_repeats),
        "--n_parallel", str(n_parallel),
        "--model", model_path,
        "--base_url", base_url,
        "--temperature", str(temperature),
        "--top_p", str(top_p),
        "--fixer_attempts_val", str(fixer_attempts_val),
        "--output_dir", out_dir,
        "--print_samples", str(print_samples),
    ]

    if eval_pregenerated_only:
        cmd.append("--eval_pregenerated_only")

    if val_datasets:
        cmd.append("--val_datasets")
        cmd.extend(val_datasets)
    else:
        if not dataset:
            raise ValueError("Either provide --val_datasets or provide --dataset.")
        cmd.extend(["--dataset", dataset, "--split", split])

    if save_results:
        cmd.append("--save_results")

    cmd.append("--include_failed_test_output" if include_failed_test_output else "--no_failed_test_output")

    if extra_flow_args.strip():
        cmd.extend(shlex.split(extra_flow_args.strip()))

    return cmd


# -----------------------------
# Main driver
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--parent_ckpt_dir", type=str, required=True)
    ap.add_argument("--ckpt_subdir", type=str, default="actor_merged")

    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--run_generator_fixer_flow_py", type=str, required=True)

    # vLLM server
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--auto_port", action="store_true",
                    help="Automatically pick a free port (recommended if you run multiple eval scripts).")
    ap.add_argument("--per_step_port_offset", type=int, default=0,
                    help="If >0, use port + (step % per_step_port_offset). Useful for parallel jobs.")
    ap.add_argument("--port_wait_timeout_s", type=float, default=600.0)
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size.")
    ap.add_argument("--dp", type=int, default=1, help="vLLM data parallel size.")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--dtype", type=str, default="auto")
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--vllm_extra_args", type=str, default="")

    # Flow eval settings
    ap.add_argument(
        "--val_datasets",
        type=str,
        default="",
        help='Space-separated list, e.g. "bugbench_human:test_small bigcodebench:test_small".',
    )
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--split", type=str, default="test_small")

    ap.add_argument("--n_tasks", type=int, default=256)
    ap.add_argument("--n_parallel", type=int, default=32)
    ap.add_argument("--n_repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--fixer_attempts_val", type=int, default=1)

    # keep existing behavior: defaults "on", provide --no_failed_test_output to disable
    ap.add_argument("--include_failed_test_output", action="store_true", default=True)
    ap.add_argument("--no_failed_test_output", action="store_false", dest="include_failed_test_output")

    ap.add_argument("--extra_flow_args", type=str, default="")

    # keep existing behavior: defaults "on", provide --no_save_results to disable
    ap.add_argument("--save_results", action="store_true", default=True)
    ap.add_argument("--no_save_results", action="store_false", dest="save_results")

    ap.add_argument("--print_samples", type=int, default=0)

    # keep existing behavior: defaults "on", provide --no_eval_pregenerated_only to disable
    ap.add_argument("--eval_pregenerated_only", action="store_true", default=True)
    ap.add_argument("--no_eval_pregenerated_only", action="store_false", dest="eval_pregenerated_only")

    # Filtering / selection
    ap.add_argument("--steps", type=str, default="",
                    help='Comma-separated steps, e.g. "10,20,30". If provided, intersects with any range filters.')
    ap.add_argument("--min_step", type=int, default=-1,
                    help="Inclusive lower bound on step (backward compatible).")
    ap.add_argument("--max_step", type=int, default=-1,
                    help="Inclusive upper bound on step (backward compatible).")

    # NEW: start/end (inclusive)
    ap.add_argument("--start_step", type=int, default=-1,
                    help="Inclusive start step to evaluate (convenience alias for min_step).")
    ap.add_argument("--end_step", type=int, default=-1,
                    help="Inclusive end step to evaluate (convenience alias for max_step).")

    args = ap.parse_args()
    ensure_dir(args.outdir)

    repo_root = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    subproc_env = env_with_repo_on_pythonpath(repo_root)

    ckpts = find_ckpts(args.parent_ckpt_dir, args.ckpt_subdir)

    wanted: Optional[Set[int]] = None
    if args.steps.strip():
        wanted = set(int(x.strip()) for x in args.steps.split(",") if x.strip())

    # Combine start/end with min/max (use most restrictive if both given)
    min_s = args.min_step
    max_s = args.max_step
    if args.start_step >= 0:
        min_s = args.start_step if min_s < 0 else max(min_s, args.start_step)
    if args.end_step >= 0:
        max_s = args.end_step if max_s < 0 else min(max_s, args.end_step)

    if min_s >= 0 and max_s >= 0 and min_s > max_s:
        raise ValueError(
            f"Invalid step range: start/min ({min_s}) > end/max ({max_s}). "
            "Use --start_step/--end_step (or --min_step/--max_step) with start <= end."
        )

    filtered: List[str] = []
    for c in ckpts:
        s = extract_step(c)
        if wanted is not None and s not in wanted:
            continue
        if min_s >= 0 and s < min_s:
            continue
        if max_s >= 0 and s > max_s:
            continue
        filtered.append(c)

    if not filtered:
        raise RuntimeError("No checkpoints left after filtering.")

    val_datasets_list = parse_val_datasets(args.val_datasets)
    if not val_datasets_list and not args.dataset:
        raise ValueError('Provide either --val_datasets "ds1:split ds2:split" or --dataset.')

    summary_rows: List[Dict[str, object]] = []

    for ckpt in filtered:
        step = extract_step(ckpt)
        step_dir = os.path.join(args.outdir, f"step_{step:06d}")
        ensure_dir(step_dir)

        server_log = os.path.join(step_dir, "vllm_server.log")
        flow_log = os.path.join(step_dir, "flow_stdout.log")
        meta_log = os.path.join(step_dir, "meta.json")

        # Choose port
        if args.auto_port:
            port = find_free_port(args.host, start_port=args.port)
        else:
            port = args.port
            if args.per_step_port_offset and args.per_step_port_offset > 0:
                port = port + (step % args.per_step_port_offset)

            if is_port_open(args.host, port):
                raise RuntimeError(
                    f"Port {port} already in use on {args.host}. "
                    f"Use --auto_port or pick a different --port."
                )

        cfg = VLLMServerConfig(
            host=args.host,
            port=port,
            tp=args.tp,
            dp=args.dp,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            trust_remote_code=True,
            dtype=args.dtype,
            enforce_eager=bool(args.enforce_eager),
            extra_args=args.vllm_extra_args,
        )

        print(f"\n=== step={step} ckpt={ckpt} ===")
        print(f"[1/3] Starting vLLM server on http://{cfg.host}:{cfg.port} ...")
        p, lf = start_vllm_server(ckpt, cfg, server_log)

        try:
            wait_vllm_ready(cfg.host, cfg.port, server_log, p, timeout_s=float(args.port_wait_timeout_s))
        except Exception:
            kill_process_tree(p)
            try:
                lf.close()
            except Exception:
                pass
            raise

        base_url = f"http://{cfg.host}:{cfg.port}/v1"

        flow_cmd = build_flow_cmd(
            flow_py=args.run_generator_fixer_flow_py,
            model_path=ckpt,
            base_url=base_url,
            out_dir=step_dir,
            val_datasets=val_datasets_list,
            dataset=args.dataset,
            split=args.split,
            n_tasks=args.n_tasks,
            n_parallel=args.n_parallel,
            n_repeats=args.n_repeats,
            temperature=args.temperature,
            top_p=args.top_p,
            fixer_attempts_val=args.fixer_attempts_val,
            include_failed_test_output=args.include_failed_test_output,
            extra_flow_args=args.extra_flow_args,
            save_results=args.save_results,
            print_samples=args.print_samples,
            eval_pregenerated_only=args.eval_pregenerated_only,
        )
        flow_cmd_str = " ".join(shlex.quote(x) for x in flow_cmd)

        print(f"[2/3] Running run_generator_fixer_flow.py ...")
        t0 = time.time()
        with open(flow_log, "w") as out_f:
            fproc = subprocess.Popen(
                flow_cmd,
                stdout=out_f,
                stderr=subprocess.STDOUT,
                env=subproc_env,
                cwd=repo_root,
            )
            rc = fproc.wait()
        dt = time.time() - t0

        print(f"[3/3] Stopping vLLM server ...")
        kill_process_tree(p)
        try:
            lf.close()
        except Exception:
            pass

        row = {
            "step": step,
            "ckpt": ckpt,
            "base_url": base_url,
            "returncode": int(rc),
            "wall_time_sec": float(dt),
            "server_log": server_log,
            "flow_log": flow_log,
            "flow_cmd": flow_cmd_str,
            "val_datasets": val_datasets_list,
            "tp": int(args.tp),
            "dp": int(args.dp),
            "single_dataset_fallback": {"dataset": args.dataset, "split": args.split},
            "eval_pregenerated_only": bool(args.eval_pregenerated_only),
            "port": int(cfg.port),
            "filters": {
                "steps": sorted(list(wanted)) if wanted is not None else None,
                "min_step_effective": min_s,
                "max_step_effective": max_s,
                "start_step": args.start_step,
                "end_step": args.end_step,
            },
        }
        summary_rows.append(row)
        with open(meta_log, "w") as f:
            json.dump(row, f, indent=2)

        if rc != 0:
            print(f"[WARN] step={step} flow failed (rc={rc}). See {flow_log}")
        else:
            print(f"[OK] step={step} done in {dt/60:.1f} min. Outputs in {step_dir}")

    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()



