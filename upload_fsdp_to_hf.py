#!/usr/bin/env python3
"""
push_verl_fsdp_ckpt_to_hf.py

Push a VERL FSDP checkpoint (typically sharded) to Hugging Face Hub.

Supports two common cases:
  1) You already have an HF-merged checkpoint (e.g., merged_hf/.../actor_merged).
     -> Upload directly.
  2) You only have sharded FSDP/DeepSpeed-style weights.
     -> Attempt to merge to HF (requires your repo's merge utility OR transformers' FSDP utilities).
        If merge isn't available, script will fail with actionable guidance.

Usage examples:

# Upload an already-merged HF checkpoint:
python push_verl_fsdp_ckpt_to_hf.py \
  --src /scratch/.../checkpoints/rllm-agent/myrun/merged_hf/global_step_140/actor_merged \
  --repo_id cc-ec/my-actor \
  --commit_message "Upload actor merged ckpt step 140"

# Discover latest checkpoint under a run dir and upload actor:
python push_verl_fsdp_ckpt_to_hf.py \
  --run_dir /scratch/.../checkpoints/rllm-agent/myrun \
  --which actor \
  --repo_id cc-ec/my-actor

# If you need to merge shards first (and you have a merge script in your codebase):
python push_verl_fsdp_ckpt_to_hf.py \
  --run_dir /scratch/.../checkpoints/rllm-agent/myrun \
  --which actor \
  --repo_id cc-ec/my-actor \
  --merge_cmd "python -m verl.utils.merge_hf --src {SRC} --dst {DST}"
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
from typing import Optional, Tuple

from huggingface_hub import HfApi, create_repo, upload_folder
from huggingface_hub.utils import HfHubHTTPError


# -------------------------
# Helpers
# -------------------------

STEP_RE = re.compile(r"global_step_(\d+)")


@dataclass
class ResolvedCheckpoint:
    src_dir: Path               # directory to upload (HF format)
    step: Optional[int] = None  # extracted step if found
    kind: str = "unknown"       # actor/critic/unknown


def _parse_step(p: Path) -> Optional[int]:
    m = STEP_RE.search(str(p))
    return int(m.group(1)) if m else None


def _find_latest_global_step_dir(run_dir: Path) -> Optional[Path]:
    # Look for .../global_step_XXX
    candidates = []
    for p in run_dir.rglob("global_step_*"):
        if p.is_dir():
            step = _parse_step(p)
            if step is not None:
                candidates.append((step, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _guess_merged_hf_dir(run_dir: Path, which: str, step_dir: Optional[Path]) -> Optional[Path]:
    """
    Common VERL layout:
      run_dir/
        merged_hf/
          global_step_140/
            actor_merged/
            critic_merged/
    """
    # 1) If step_dir exists, search near it for merged_hf paths
    search_roots = []
    if step_dir is not None:
        search_roots.append(step_dir)
        # also try sibling merged_hf
        search_roots.append(run_dir / "merged_hf")

    else:
        search_roots.append(run_dir)

    which_lower = which.lower()
    for root in search_roots:
        if not root.exists():
            continue
        # Prefer exact names
        exact = list(root.rglob(f"{which_lower}_merged"))
        if exact:
            # choose latest-step among them
            exact.sort(key=lambda p: (_parse_step(p) or -1))
            return exact[-1]
        # Fall back to any folder that looks like merged HF (has config.json + model weights)
        for p in root.rglob("*"):
            if not p.is_dir():
                continue
            if (p / "config.json").exists() and (
                (p / "model.safetensors").exists()
                or any(p.glob("model-*.safetensors"))
                or (p / "pytorch_model.bin").exists()
                or any(p.glob("pytorch_model-*.bin"))
            ):
                return p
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


def _ensure_config_and_tokenizer(dst: Path, base_model: Optional[str]) -> None:
    """
    Some merged checkpoints already have config/tokenizer. If missing, we try to patch.
    For tokenizers, we don't create tokenizer files (those come from base model),
    but we can add `auto_map` or keep minimal config if user supplies base_model.
    """
    cfg_path = dst / "config.json"
    if cfg_path.exists():
        return

    if not base_model:
        raise RuntimeError(
            f"{dst} is missing config.json. Provide --base_model (e.g., meta-llama/Llama-3.1-8B-Instruct) "
            "so we can fetch/derive config, or merge into an HF dir that already contains config.json."
        )

    # Minimal config that points to base model via _name_or_path.
    # (Best practice: copy base model's config.json, but that requires network access.)
    cfg = {"_name_or_path": base_model}
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _run_merge_cmd(merge_cmd: str, src: Path, dst: Path) -> None:
    """
    User-specified merge command. Uses {SRC} and {DST} templating.
    Example:
      --merge_cmd "python -m verl.utils.merge_hf --src {SRC} --dst {DST}"
    """
    cmd = merge_cmd.format(SRC=str(src), DST=str(dst))
    print(f"[merge] running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def resolve_checkpoint(
    src: Optional[Path],
    run_dir: Optional[Path],
    which: str,
) -> ResolvedCheckpoint:
    if src is not None:
        step = _parse_step(src)
        return ResolvedCheckpoint(src_dir=src, step=step, kind=which)

    if run_dir is None:
        raise ValueError("Provide either --src (explicit HF dir) or --run_dir (to auto-discover latest).")

    step_dir = _find_latest_global_step_dir(run_dir)
    merged = _guess_merged_hf_dir(run_dir, which=which, step_dir=step_dir)

    if merged is None:
        raise RuntimeError(
            f"Could not find a merged HF checkpoint under {run_dir}. "
            "Either point --src to an HF model dir, or provide --merge_cmd to merge shards first."
        )
    return ResolvedCheckpoint(src_dir=merged, step=_parse_step(merged), kind=which)


def push_to_hf(
    folder: Path,
    repo_id: str,
    private: bool,
    commit_message: str,
    revision: Optional[str],
    token: Optional[str],
    ignore_patterns: Tuple[str, ...] = (".DS_Store", "*/__pycache__/*", "*.pt", "*.ckpt"),
) -> None:
    api = HfApi(token=token)

    try:
        create_repo(repo_id, private=private, exist_ok=True, token=token)
    except HfHubHTTPError as e:
        raise RuntimeError(f"Failed creating/accessing repo {repo_id}: {e}") from e

    upload_folder(
        repo_id=repo_id,
        folder_path=str(folder),
        path_in_repo="",
        commit_message=commit_message,
        revision=revision,
        ignore_patterns=list(ignore_patterns),
        token=token,
    )

    print(f"[hf] uploaded {folder} -> {repo_id}" + (f" (rev={revision})" if revision else ""))


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=None,
                    help="Path to an HF-formatted model dir to upload (must contain config.json + weights).")
    ap.add_argument("--run_dir", type=str, default=None,
                    help="VERL run dir; script will find latest global_step and a merged_hf folder.")
    ap.add_argument("--which", type=str, default="actor", choices=["actor", "critic", "model", "unknown"],
                    help="Which component to upload (used for auto-discovery of actor_merged/critic_merged).")

    ap.add_argument("--repo_id", type=str, required=True,
                    help="HF repo id like 'org/name' (e.g., 'cc-ec/my-run-actor').")
    ap.add_argument("--private", action="store_true", help="Create/upload as a private repo.")
    ap.add_argument("--revision", type=str, default=None, help="Branch name (optional).")
    ap.add_argument("--commit_message", type=str, default="Upload VERL checkpoint", help="Commit message.")

    ap.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"),
                    help="HF token (or set HF_TOKEN/HUGGINGFACE_HUB_TOKEN env var).")

    ap.add_argument("--merge_cmd", type=str, default=None,
                    help="Optional merge command template to produce an HF dir if src is sharded. "
                         "Use {SRC} and {DST} placeholders.")
    ap.add_argument("--base_model", type=str, default=None,
                    help="Optional base model id to help patch missing config.json (if needed).")

    ap.add_argument("--workdir", type=str, default="./hf_upload_tmp",
                    help="Temp directory used when merging shards.")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve() if args.src else None
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    workdir = Path(args.workdir).expanduser().resolve()

    ckpt = resolve_checkpoint(src=src, run_dir=run_dir, which=args.which)
    print(f"[resolve] src_dir={ckpt.src_dir} step={ckpt.step} kind={ckpt.kind}")

    if _is_hf_model_dir(ckpt.src_dir):
        hf_dir = ckpt.src_dir
    else:
        if not args.merge_cmd:
            raise RuntimeError(
                f"{ckpt.src_dir} does not look like an HF model dir (missing config.json/weights). "
                "Provide --merge_cmd to merge shards into HF format, or point --src to a merged HF directory."
            )
        # Merge to workdir/<repo_name or step>/
        dst = workdir / (f"{args.which}_merged_step_{ckpt.step}" if ckpt.step is not None else f"{args.which}_merged")
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        _run_merge_cmd(args.merge_cmd, src=ckpt.src_dir, dst=dst)
        _ensure_config_and_tokenizer(dst, base_model=args.base_model)
        hf_dir = dst

    # Ensure config exists (some merges forget it)
    _ensure_config_and_tokenizer(hf_dir, base_model=args.base_model)

    push_to_hf(
        folder=hf_dir,
        repo_id=args.repo_id,
        private=args.private,
        commit_message=args.commit_message,
        revision=args.revision,
        token=args.token,
    )


if __name__ == "__main__":
    main()