#!/usr/bin/env python3
"""
upload_many_fsdp_to_hf.py

Upload MANY merged HF checkpoints (or merge+upload) into ONE HF repo, keeping each
checkpoint in a separate subfolder (global_step_XXX/...).

Examples:

# Upload actor merged ckpts for steps 10,20,30 into one repo:
python upload_many_fsdp_to_hf.py \
  --run_dir /scratch/.../checkpoints/rllm-agent/myrun \
  --which actor \
  --repo_id cc-ec/my-actor-ckpts \
  --steps 10,20,30 \
  --commit_prefix "Upload actor"

# Upload ALL steps found:
python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/1-20-large-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-v3-merged \
  --which actor \
  --repo_id cchoi1/selfplay_large_ckpts \
  --all

python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/500_all_embed_diff_bcb-marlowe-merged \
  --which actor \
  --repo_id cchoi1/selfplay_ours_large_500_ckpts \
  --all

python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/200_all_embed_diff_bcb-marlowe-merged \
  --which actor \
  --repo_id cchoi1/selfplay_ours_large_200_ckpts \
  --all

python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/10_all_embed_diff_bcb-marlowe-merged \
  --which actor \
  --repo_id cchoi1/selfplay_ours_large_10_ckpts \
  --all

python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/large-bcb-target-frozen-generator-fixer-qwen2.5-coder-7b-marlowe-merged \
  --which actor \
  --repo_id cchoi1/fixer_large_ckpts \
  --all

python upload_many_fsdp_to_hf.py \
  --run_dir ~/rllm/checkpoints/rllm-agent/1-20-large-embed-diff-bcb-generator-fixer-qwen2.5-coder-7b-marlowe-merged \
  --which actor \
  --repo_id cchoi1/selfplay_ours_embed_nomix_large_ckpts \
  --all

# If you need to merge shards first:
python upload_many_fsdp_to_hf.py \
  --run_dir /scratch/.../checkpoints/rllm-agent/myrun \
  --which actor \
  --repo_id cc-ec/my-actor-ckpts \
  --all \
  --merge_cmd "python -m verl.utils.merge_hf --src {SRC} --dst {DST}" \
  --base_model meta-llama/Llama-3.1-8B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

from huggingface_hub import HfApi, create_repo, upload_folder
from huggingface_hub.utils import HfHubHTTPError

STEP_RE = re.compile(r"global_step_(\d+)")


@dataclass
class ResolvedCheckpoint:
    src_dir: Path
    step: Optional[int] = None
    kind: str = "unknown"


def _parse_step(p: Path) -> Optional[int]:
    m = STEP_RE.search(str(p))
    return int(m.group(1)) if m else None


def _find_step_dirs(run_dir: Path) -> list[Path]:
    # Only top-level-ish: but rglob is fine if your layout varies.
    step_dirs = []
    for p in run_dir.rglob("global_step_*"):
        if p.is_dir():
            step = _parse_step(p)
            if step is not None:
                step_dirs.append(p)
    # de-dup by step (keep shortest path if duplicates exist)
    by_step: dict[int, Path] = {}
    for p in step_dirs:
        s = _parse_step(p)
        assert s is not None
        if s not in by_step or len(str(p)) < len(str(by_step[s])):
            by_step[s] = p
    return [by_step[s] for s in sorted(by_step.keys())]


def _guess_merged_hf_dir(run_dir: Path, which: str, step: int) -> Optional[Path]:
    """
    Prefer: run_dir/merged_hf/global_step_{step}/{which}_merged
    Fall back: search for any {which}_merged under that step subtree.
    """
    which_lower = which.lower()
    preferred = run_dir / "merged_hf" / f"global_step_{step}" / f"{which_lower}_merged"
    if preferred.exists():
        return preferred

    step_root = run_dir / f"global_step_{step}"
    candidates = []
    for root in [run_dir / "merged_hf" / f"global_step_{step}", step_root]:
        if not root.exists():
            continue
        for p in root.rglob(f"{which_lower}_merged"):
            if p.is_dir():
                candidates.append(p)
    if candidates:
        # if multiple, pick the one closest to run_dir
        candidates.sort(key=lambda p: len(str(p)))
        return candidates[0]
    return None


def _is_hf_model_dir(d: Path) -> bool:
    if not d.exists() or not d.is_dir():
        return False
    if not (d / "config.json").exists():
        return False
    has_weights = (
        (d / "model.safetensors").exists()
        or any(d.glob("model-*.safetensors"))
        or (d / "pytorch_model.bin").exists()
        or any(d.glob("pytorch_model-*.bin"))
    )
    return has_weights


def _ensure_config(dst: Path, base_model: Optional[str]) -> None:
    cfg_path = dst / "config.json"
    if cfg_path.exists():
        return
    if not base_model:
        raise RuntimeError(
            f"{dst} missing config.json. Provide --base_model to write a minimal config."
        )
    cfg_path.write_text(json.dumps({"_name_or_path": base_model}, indent=2), encoding="utf-8")


def _run_merge_cmd(merge_cmd: str, src: Path, dst: Path) -> None:
    cmd = merge_cmd.format(SRC=str(src), DST=str(dst))
    print(f"[merge] {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def _create_repo_if_needed(repo_id: str, private: bool, token: Optional[str]) -> None:
    try:
        create_repo(repo_id, private=private, exist_ok=True, token=token)
    except HfHubHTTPError as e:
        raise RuntimeError(f"Failed creating/accessing repo {repo_id}: {e}") from e


def _upload_step(
    *,
    api: HfApi,
    hf_dir: Path,
    repo_id: str,
    step: int,
    which: str,
    commit_message: str,
    revision: Optional[str],
    token: Optional[str],
    ignore_patterns: Tuple[str, ...],
) -> None:
    # Put each ckpt into its own folder on HF to avoid overwriting.
    # Example: global_step_140/actor_merged/<files...>
    path_in_repo = f"global_step_{step}/{hf_dir.name}"

    upload_folder(
        repo_id=repo_id,
        folder_path=str(hf_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
        revision=revision,
        ignore_patterns=list(ignore_patterns),
        token=token,
    )
    print(f"[hf] uploaded step {step}: {hf_dir} -> {repo_id}:{path_in_repo}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--which", type=str, default="actor", choices=["actor", "critic", "model", "unknown"])

    ap.add_argument("--repo_id", type=str, required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--revision", type=str, default=None)

    ap.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))

    ap.add_argument("--steps", type=str, default=None,
                    help="Comma-separated list like 10,20,30. Mutually exclusive with --all.")
    ap.add_argument("--all", action="store_true", help="Upload all discovered global_step_*.")

    ap.add_argument("--commit_prefix", type=str, default="Upload VERL checkpoint",
                    help='Commit message prefix (step will be appended).')

    ap.add_argument("--merge_cmd", type=str, default=None,
                    help="Optional merge command template. Use {SRC} and {DST}.")
    ap.add_argument("--base_model", type=str, default=None,
                    help="Base model id to write minimal config.json if missing.")

    ap.add_argument("--workdir", type=str, default="./hf_upload_tmp",
                    help="Temp dir when merging shards.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    workdir = Path(args.workdir).expanduser().resolve()

    step_dirs = _find_step_dirs(run_dir)
    found_steps = [_parse_step(p) for p in step_dirs]
    found_steps = [s for s in found_steps if s is not None]

    if args.all:
        steps = found_steps
    else:
        if not args.steps:
            raise SystemExit("Provide --all or --steps 10,20,30")
        steps = [int(x) for x in args.steps.split(",") if x.strip()]

    steps = [s for s in steps if s in set(found_steps)]
    if not steps:
        raise SystemExit(f"No requested steps found under {run_dir}. Found: {found_steps[:20]}...")

    ignore_patterns = (".DS_Store", "*/__pycache__/*", "*.pt", "*.ckpt")

    api = HfApi(token=args.token)
    _create_repo_if_needed(args.repo_id, private=args.private, token=args.token)

    for step in steps:
        merged = _guess_merged_hf_dir(run_dir, which=args.which, step=step)
        if merged is None:
            raise RuntimeError(
                f"Could not find merged HF dir for step {step}. "
                f"Expected something like merged_hf/global_step_{step}/{args.which}_merged. "
                "If you only have shards, pass --merge_cmd."
            )

        src_dir = merged
        if _is_hf_model_dir(src_dir):
            hf_dir = src_dir
        else:
            if not args.merge_cmd:
                raise RuntimeError(
                    f"{src_dir} not an HF model dir (missing config/weights). Provide --merge_cmd."
                )
            dst = workdir / f"{args.which}_merged_step_{step}"
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            _run_merge_cmd(args.merge_cmd, src=src_dir, dst=dst)
            _ensure_config(dst, base_model=args.base_model)
            hf_dir = dst

        _ensure_config(hf_dir, base_model=args.base_model)

        commit_message = f"{args.commit_prefix} step {step} ({args.which})"
        _upload_step(
            api=api,
            hf_dir=hf_dir,
            repo_id=args.repo_id,
            step=step,
            which=args.which,
            commit_message=commit_message,
            revision=args.revision,
            token=args.token,
            ignore_patterns=ignore_patterns,
        )


if __name__ == "__main__":
    main()
