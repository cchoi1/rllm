#!/usr/bin/env python3
"""
sweep_one_side_ckpts.py

Run run_generator_fixer_flow.py multiple times while:
- sweeping EITHER generator checkpoints OR fixer checkpoints
- keeping the other side fixed

Key design:
- Keep the FIXED side server running across the whole sweep.
- Restart ONLY the swept side server per checkpoint.

Why served_model_name matters:
- OpenAIEngine(model=...) sends "model": <string> in request.
- vLLM must be configured with --served-model-name matching that string.
- AutoTokenizer.from_pretrained(...) also uses that same string.

NOTE:
- Args meant for run_generator_fixer_flow.py must go AFTER `--`.

Example: sweep FIXER, keep generator fixed
  python examples/bugs_refactor/sweep_one_side_ckpts.py \
    --run_script examples/bugs_refactor/run_generator_fixer_flow.py \
    --served_model_name Qwen/Qwen2.5-Coder-7B-Instruct \
    --sweep fixer \
    --fixed_generator_ckpt ~/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_40/actor_merged \
    --fixer_ckpt_parent_dir ~/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged \
    --gen_port 30000 --fix_port 31000 --tp 1 \
    --gen_cuda_visible_devices 0 --fix_cuda_visible_devices 1 \
    -- \
    --val_datasets bigcodebench:test_small \
    --n_parallel 32 \
    --save_results --output_dir logs/sweep_one_side --print_samples 0

Example: sweep GENERATOR, keep fixer fixed
  python examples/bugs_refactor/sweep_one_side_ckpts.py \
    --run_script examples/bugs_refactor/run_generator_fixer_flow.py \
    --served_model_name Qwen/Qwen2.5-Coder-7B-Instruct \
    --sweep generator \
    --fixed_fixer_ckpt ~/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged/global_step_40/actor_merged \
    --generator_ckpt_parent_dir ~/rllm/checkpoints/rllm-agent/bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged \
    --gen_port 30000 --fix_port 31000 --tp 1 \
    --gen_cuda_visible_devices 0 --fix_cuda_visible_devices 1 \
    -- \
    --val_datasets bigcodebench:test_small \
    --n_parallel 32 \
    --save_results --output_dir logs/sweep_one_side --print_samples 0
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import urllib.error
import urllib.request

STEP_RE = re.compile(r"(?:global_step_|step_)(\d+)")


def http_get(url: str, timeout_s: float = 2.0) -> Optional[bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError):
        return None


def wait_for_openai_server(base_url_v1: str, timeout_s: int = 180) -> None:
    models_url = base_url_v1.rstrip("/") + "/models"
    t0 = time.time()
    while True:
        data = http_get(models_url, timeout_s=2.0)
        if data:
            return
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"Timed out waiting for server at {models_url}")
        time.sleep(1.0)


def start_vllm_server(
    ckpt_path: str,
    port: int,
    served_model_name: str,
    tp: int = 1,
    gpu_mem_util: float = 0.90,
    extra_args: Optional[List[str]] = None,
    log_file: Optional[str] = None,
    cuda_visible_devices: Optional[str] = None,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        ckpt_path,
        "--served-model-name",
        served_model_name,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
    ]
    if extra_args:
        cmd.extend(extra_args)

    stdout = stderr = None
    f = None
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        f = open(log_file, "wb")
        stdout = f
        stderr = subprocess.STDOUT

    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    proc = subprocess.Popen(
        cmd,
        stdout=stdout,
        stderr=stderr,
        preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        env=env,
    )
    proc._log_fh = f  # type: ignore[attr-defined]
    return proc


def stop_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass


def step_key(p: Path) -> Tuple[int, str]:
    """
    Sort checkpoints by extracted step number if present, else lexicographically.
    Returns (step_or_big, path_str).
    """
    s = str(p)
    m = STEP_RE.search(s)
    if m:
        return (int(m.group(1)), s)
    return (10**18, s)


def discover_ckpts(parent_dir: str, ckpt_glob: str, max_ckpts: int = -1) -> List[str]:
    """
    Discover checkpoint directories under parent_dir using ckpt_glob.
    Returns sorted list of absolute paths.
    """
    root = Path(parent_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint parent dir does not exist: {root}")

    matches = sorted(root.glob(ckpt_glob), key=step_key)
    matches = [p for p in matches if p.is_dir()]
    if max_ckpts and max_ckpts > 0:
        matches = matches[:max_ckpts]
    return [str(p.resolve()) for p in matches]


def tag_from_ckpt(ckpt_path: str) -> str:
    p = Path(ckpt_path)
    if p.name == "actor_merged":
        return p.parent.name
    return p.name


def rewrite_output_dir(passthrough: List[str], suffix: str) -> List[str]:
    out = list(passthrough)
    if "--output_dir" in out:
        i = out.index("--output_dir")
        if i + 1 < len(out):
            base = Path(out[i + 1])
            out[i + 1] = str(base / suffix)
        else:
            out += ["--output_dir", str(Path("logs") / "sweep" / suffix)]
    else:
        out += ["--output_dir", str(Path("logs") / "sweep" / suffix)]
    return out


def find_repo_root(run_script: str) -> str:
    """
    Infer repo root as the directory that contains 'examples/'.
    We walk up from the run_script path until we find examples/.
    """
    p = Path(run_script).expanduser().resolve()
    for parent in [p.parent] + list(p.parents):
        if (parent / "examples").is_dir():
            return str(parent)
    # Fallback: current working directory
    return str(Path.cwd())


def run_eval(
    run_script: str,
    served_model_name: str,
    gen_base_url: str,
    fix_base_url: str,
    passthrough_args: List[str],
    env: Optional[dict] = None,
) -> int:
    repo_root = find_repo_root(run_script)

    cmd = [
        sys.executable,
        str(Path(run_script).expanduser().resolve()),
        "--model",
        served_model_name,
        "--base_url",
        gen_base_url,
        "--fixer_model",
        served_model_name,
        "--fixer_base_url",
        fix_base_url,
    ] + passthrough_args

    run_env = (env or os.environ.copy()).copy()

    # Ensure repo root is on PYTHONPATH so `import examples...` works
    existing_pp = run_env.get("PYTHONPATH", "")
    if existing_pp:
        run_env["PYTHONPATH"] = repo_root + os.pathsep + existing_pp
    else:
        run_env["PYTHONPATH"] = repo_root

    print(f"\n[eval] cwd={repo_root}")
    print("[eval] PYTHONPATH=" + run_env["PYTHONPATH"])
    print("[eval] " + " ".join(shlex.quote(x) for x in cmd))

    return subprocess.call(cmd, env=run_env, cwd=repo_root)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_script", required=True, help="Path to run_generator_fixer_flow.py")
    ap.add_argument("--served_model_name", required=True, help="Stable model name used in requests/tokenizer")

    ap.add_argument("--sweep", choices=["fixer", "generator"], required=True, help="Which side to sweep")

    ap.add_argument("--fixed_generator_ckpt", default=None, help="Generator ckpt path (required if sweeping fixer)")
    ap.add_argument("--fixed_fixer_ckpt", default=None, help="Fixer ckpt path (required if sweeping generator)")

    # Explicit lists (optional if parent dir provided)
    ap.add_argument("--generator_ckpts", nargs="*", default=[], help="Generator ckpts to sweep (when --sweep generator)")
    ap.add_argument("--fixer_ckpts", nargs="*", default=[], help="Fixer ckpts to sweep (when --sweep fixer)")

    # Parent dirs to discover ckpts from (take precedence over explicit lists)
    ap.add_argument("--generator_ckpt_parent_dir", default=None, help="Parent dir containing generator checkpoints to sweep")
    ap.add_argument("--fixer_ckpt_parent_dir", default=None, help="Parent dir containing fixer checkpoints to sweep")
    ap.add_argument("--ckpt_glob", default="global_step_*/actor_merged", help="Glob pattern under parent dir to find ckpts")
    ap.add_argument("--max_ckpts", type=int, default=-1, help="Optional cap on number of discovered checkpoints")

    ap.add_argument("--gen_port", type=int, default=30000)
    ap.add_argument("--fix_port", type=int, default=31000)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)

    ap.add_argument("--vllm_log_dir", default="logs/vllm_sweep_one_side")
    ap.add_argument("--ready_timeout_s", type=int, default=240)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--stop_on_error", action="store_true")

    # NEW: explicitly pin GPUs (defaults requested)
    ap.add_argument("--gen_cuda_visible_devices", default="0", help='CUDA_VISIBLE_DEVICES for generator vLLM (default: "0")')
    ap.add_argument("--fix_cuda_visible_devices", default="1", help='CUDA_VISIBLE_DEVICES for fixer vLLM (default: "1")')

    ap.add_argument("passthrough", nargs=argparse.REMAINDER, help="Args after `--` forwarded to run_generator_fixer_flow.py")
    args = ap.parse_args()

    passthrough = args.passthrough
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    gen_base_url = f"http://localhost:{args.gen_port}/v1"
    fix_base_url = f"http://localhost:{args.fix_port}/v1"

    sweep_side = args.sweep

    # Build sweep checkpoint list from parent dir if provided
    if sweep_side == "fixer":
        if not args.fixed_generator_ckpt:
            raise SystemExit("ERROR: --fixed_generator_ckpt is required when --sweep fixer")

        fixed_ckpt = str(Path(args.fixed_generator_ckpt).expanduser().resolve())

        if args.fixer_ckpt_parent_dir:
            sweep_ckpts = discover_ckpts(args.fixer_ckpt_parent_dir, args.ckpt_glob, args.max_ckpts)
        else:
            sweep_ckpts = [str(Path(x).expanduser().resolve()) for x in args.fixer_ckpts]

        fixed_role, sweep_role = "generator", "fixer"

    else:
        if not args.fixed_fixer_ckpt:
            raise SystemExit("ERROR: --fixed_fixer_ckpt is required when --sweep generator")

        fixed_ckpt = str(Path(args.fixed_fixer_ckpt).expanduser().resolve())

        if args.generator_ckpt_parent_dir:
            sweep_ckpts = discover_ckpts(args.generator_ckpt_parent_dir, args.ckpt_glob, args.max_ckpts)
        else:
            sweep_ckpts = [str(Path(x).expanduser().resolve()) for x in args.generator_ckpts]

        fixed_role, sweep_role = "fixer", "generator"

    if not sweep_ckpts:
        raise SystemExit(
            "ERROR: No sweep checkpoints found. Provide an explicit list (--*_ckpts) or a parent dir (--*_ckpt_parent_dir)."
        )

    print("\n" + "=" * 110)
    print(f"[config] sweep_side: {sweep_side}")
    print(f"[config] fixed_role: {fixed_role}  fixed_ckpt: {fixed_ckpt}")
    print(f"[config] sweep_role: {sweep_role}  n_ckpts: {len(sweep_ckpts)}")
    print(f"[config] ckpt_glob: {args.ckpt_glob}")
    print(f"[config] served_model_name: {args.served_model_name}")
    print(f"[config] gen_base_url: {gen_base_url}  CUDA_VISIBLE_DEVICES(gen)={args.gen_cuda_visible_devices}")
    print(f"[config] fix_base_url: {fix_base_url}  CUDA_VISIBLE_DEVICES(fix)={args.fix_cuda_visible_devices}")
    print("=" * 110)

    if args.dry_run:
        for ckpt in sweep_ckpts:
            run_suffix = (
                f"gen_{tag_from_ckpt(fixed_ckpt)}__fix_{tag_from_ckpt(ckpt)}"
                if sweep_side == "fixer"
                else f"gen_{tag_from_ckpt(ckpt)}__fix_{tag_from_ckpt(fixed_ckpt)}"
            )
            print(f"[dry_run] Would run: {run_suffix}  ckpt={ckpt}")
        return

    fixed_proc = None
    try:
        # Start fixed-side server ONCE
        if fixed_role == "generator":
            fixed_port = args.gen_port
            fixed_log = str(Path(args.vllm_log_dir) / f"vllm_fixed_gen_{tag_from_ckpt(fixed_ckpt)}.log")
            fixed_ready_url = gen_base_url
            fixed_cuda = args.gen_cuda_visible_devices
        else:
            fixed_port = args.fix_port
            fixed_log = str(Path(args.vllm_log_dir) / f"vllm_fixed_fix_{tag_from_ckpt(fixed_ckpt)}.log")
            fixed_ready_url = fix_base_url
            fixed_cuda = args.fix_cuda_visible_devices

        fixed_proc = start_vllm_server(
            ckpt_path=fixed_ckpt,
            port=fixed_port,
            served_model_name=args.served_model_name,
            tp=args.tp,
            gpu_mem_util=args.gpu_mem_util,
            log_file=fixed_log,
            cuda_visible_devices=fixed_cuda,
        )
        print(f"[vllm] FIXED {fixed_role} started PID={fixed_proc.pid}, log={fixed_log}")
        print(f"[vllm] FIXED {fixed_role} CUDA_VISIBLE_DEVICES={fixed_cuda} tp={args.tp}")
        wait_for_openai_server(fixed_ready_url, timeout_s=args.ready_timeout_s)
        print(f"[vllm] FIXED {fixed_role} ready.")

        # Sweep loop: restart only the swept side
        for ckpt in sweep_ckpts:
            sweep_proc = None
            try:
                ckpt_tag = tag_from_ckpt(ckpt)
                fixed_tag = tag_from_ckpt(fixed_ckpt)

                if sweep_role == "generator":
                    sweep_port = args.gen_port
                    sweep_ready_url = gen_base_url
                    sweep_log = str(Path(args.vllm_log_dir) / f"vllm_sweep_gen_{ckpt_tag}.log")
                    run_suffix = f"gen_{ckpt_tag}__fix_{fixed_tag}"
                    sweep_cuda = args.gen_cuda_visible_devices
                else:
                    sweep_port = args.fix_port
                    sweep_ready_url = fix_base_url
                    sweep_log = str(Path(args.vllm_log_dir) / f"vllm_sweep_fix_{ckpt_tag}.log")
                    run_suffix = f"gen_{fixed_tag}__fix_{ckpt_tag}"
                    sweep_cuda = args.fix_cuda_visible_devices

                print("\n" + "-" * 110)
                print(f"[sweep] {sweep_role}_ckpt: {ckpt}")
                print(f"[sweep] run_suffix: {run_suffix}")
                print(f"[sweep] {sweep_role} CUDA_VISIBLE_DEVICES={sweep_cuda} tp={args.tp}")
                print("-" * 110)

                sweep_proc = start_vllm_server(
                    ckpt_path=ckpt,
                    port=sweep_port,
                    served_model_name=args.served_model_name,
                    tp=args.tp,
                    gpu_mem_util=args.gpu_mem_util,
                    log_file=sweep_log,
                    cuda_visible_devices=sweep_cuda,
                )
                print(f"[vllm] SWEEP {sweep_role} started PID={sweep_proc.pid}, log={sweep_log}")
                wait_for_openai_server(sweep_ready_url, timeout_s=args.ready_timeout_s)
                print(f"[vllm] SWEEP {sweep_role} ready.")

                passthrough_run = rewrite_output_dir(passthrough, run_suffix)

                rc = run_eval(
                    run_script=args.run_script,
                    served_model_name=args.served_model_name,
                    gen_base_url=gen_base_url,
                    fix_base_url=fix_base_url,
                    passthrough_args=passthrough_run,
                    env=os.environ.copy(),
                )
                print(f"[eval] Return code: {rc}")
                if rc != 0 and args.stop_on_error:
                    raise RuntimeError(f"Eval failed for {run_suffix} (rc={rc})")

            finally:
                if sweep_proc is not None:
                    print(f"[vllm] Stopping SWEEP {sweep_role}...")
                    stop_process_tree(sweep_proc)
                    print(f"[vllm] SWEEP {sweep_role} stopped.")

    finally:
        if fixed_proc is not None:
            print(f"[vllm] Stopping FIXED {fixed_role}...")
            stop_process_tree(fixed_proc)
            print(f"[vllm] FIXED {fixed_role} stopped.")

    print("\n✅ Sweep complete.")


if __name__ == "__main__":
    main()

