#!/usr/bin/env python3
"""
merge_and_upload_ckpts.py

Unified: merge VERL/FSDP checkpoints -> HF format, then upload to Hugging Face.

Supports MANY "jobs" from a JSONL manifest, where each job can specify:
- ckpt_root: local directory containing global_step_*/{which} shards
- out_root: where to write merged HF dirs
- repo_id: HF repo name (per job)
- which: actor|critic|model (subdir to merge)
- steps: comma list OR "all"
- path_layout: how to store on HF (default: global_step_{N}/{which}_merged)
- private / revision / commit_prefix / token

Typical layout expected:
  <ckpt_root>/global_step_10/actor     (sharded)
  <out_root>/global_step_10/actor_merged  (HF-like after merge)

Merge command used (same as your bash):
  python -m verl.model_merger merge --backend fsdp --local_dir <SRC> --target_dir <DST>

Example:
  python merge_and_upload_ckpts.py --jobs runs_to_upload.jsonl

JSONL format: one JSON object per line. See example manifest below.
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
from typing import Any, Dict, Iterable, List, Optional, Tuple

from huggingface_hub import HfApi, create_repo, upload_folder
from huggingface_hub.utils import HfHubHTTPError

STEP_RE = re.compile(r"global_step_(\d+)")


def _parse_step(p: Path) -> Optional[int]:
    m = STEP_RE.search(str(p))
    return int(m.group(1)) if m else None


def _find_step_dirs(ckpt_root: Path) -> List[Path]:
    """
    Find step dirs under ckpt_root: global_step_*
    """
    step_dirs = []
    for p in ckpt_root.glob("global_step_*"):
        if p.is_dir() and _parse_step(p) is not None:
            step_dirs.append(p)
    # sort by numeric step
    step_dirs.sort(key=lambda p: _parse_step(p) or 0)
    return step_dirs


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


def _ensure_repo(repo_id: str, private: bool, token: Optional[str]) -> None:
    try:
        create_repo(repo_id, private=private, exist_ok=True, token=token)
    except HfHubHTTPError as e:
        raise RuntimeError(f"Failed creating/accessing repo {repo_id}: {e}") from e


def _run_merge_fsdp(src_dir: Path, dst_dir: Path) -> None:
    """
    Run VERL merge tool (same as your bash loop).
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        str(src_dir),
        "--target_dir",
        str(dst_dir),
    ]
    print(f"[merge] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _upload_dir(
    *,
    hf_dir: Path,
    repo_id: str,
    path_in_repo: str,
    commit_message: str,
    revision: Optional[str],
    token: Optional[str],
    ignore_patterns: Tuple[str, ...],
) -> None:
    upload_folder(
        repo_id=repo_id,
        folder_path=str(hf_dir),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
        revision=revision,
        ignore_patterns=list(ignore_patterns),
        token=token,
    )
    print(f"[hf] uploaded -> {repo_id}:{path_in_repo}")


def _parse_steps_arg(steps: str, found_steps: List[int]) -> List[int]:
    steps = steps.strip().lower()
    if steps == "all":
        return found_steps
    out = []
    for x in steps.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    # keep only those that exist
    found = set(found_steps)
    out = [s for s in out if s in found]
    return out


@dataclass
class Job:
    ckpt_root: Path
    out_root: Path
    repo_id: str
    which: str = "actor"  # actor|critic|model
    steps: str = "all"    # "all" or "10,20,30"
    private: bool = False
    revision: Optional[str] = None
    commit_prefix: str = "Upload merged ckpt"
    token: Optional[str] = None
    # where to place on HF; formatted with {step} and {which} and {merged_name}
    # default keeps your old convention:
    #   global_step_10/actor_merged/<files>
    path_layout: str = "global_step_{step}/{merged_name}"
    # if True, upload only (assumes merged already exists)
    upload_only: bool = False
    # if True, merge only (no upload)
    merge_only: bool = False


def _job_from_dict(d: Dict[str, Any], default_token: Optional[str]) -> Job:
    ckpt_root = Path(d["ckpt_root"]).expanduser().resolve()
    out_root = Path(d["out_root"]).expanduser().resolve()
    repo_id = d["repo_id"]

    which = d.get("which", "actor")
    steps = d.get("steps", "all")
    private = bool(d.get("private", False))
    revision = d.get("revision", None)
    commit_prefix = d.get("commit_prefix", "Upload merged ckpt")
    token = d.get("token", default_token)
    path_layout = d.get("path_layout", "global_step_{step}/{merged_name}")
    upload_only = bool(d.get("upload_only", False))
    merge_only = bool(d.get("merge_only", False))

    return Job(
        ckpt_root=ckpt_root,
        out_root=out_root,
        repo_id=repo_id,
        which=which,
        steps=steps,
        private=private,
        revision=revision,
        commit_prefix=commit_prefix,
        token=token,
        path_layout=path_layout,
        upload_only=upload_only,
        merge_only=merge_only,
    )


def load_jobs_jsonl(path: Path, default_token: Optional[str]) -> List[Job]:
    jobs: List[Job] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid JSON on line {i} of {path}: {e}") from e
        jobs.append(_job_from_dict(d, default_token))
    if not jobs:
        raise RuntimeError(f"No jobs found in {path}")
    return jobs


def run_job(job: Job) -> None:
    print("\n" + "=" * 90)
    print(f"[job] ckpt_root={job.ckpt_root}")
    print(f"[job] out_root={job.out_root}")
    print(f"[job] repo_id={job.repo_id} which={job.which} steps={job.steps}")
    print("=" * 90)

    job.out_root.mkdir(parents=True, exist_ok=True)

    step_dirs = _find_step_dirs(job.ckpt_root)
    found_steps = [s for s in (_parse_step(p) for p in step_dirs) if s is not None]
    if not found_steps:
        raise RuntimeError(f"No global_step_* dirs found under {job.ckpt_root}")

    steps = _parse_steps_arg(job.steps, found_steps)
    if not steps:
        raise RuntimeError(
            f"No requested steps found under {job.ckpt_root}. Found steps: {found_steps[:50]}"
        )

    ignore_patterns = (".DS_Store", "*/__pycache__/*", "*.pt", "*.ckpt")

    # ensure repo exists if uploading
    if not job.merge_only:
        _ensure_repo(job.repo_id, private=job.private, token=job.token)

    for step in steps:
        step_dir = job.ckpt_root / f"global_step_{step}"
        src_dir = step_dir / job.which
        if not src_dir.exists():
            raise RuntimeError(f"Missing source dir for step {step}: {src_dir}")

        merged_name = f"{job.which}_merged"
        dst_dir = job.out_root / f"global_step_{step}" / merged_name

        # merge (unless upload_only)
        if not job.upload_only:
            if _is_hf_model_dir(dst_dir):
                print(f"[skip] already merged: {dst_dir}")
            else:
                if dst_dir.exists():
                    # partial merge leftovers can be confusing; clean it
                    shutil.rmtree(dst_dir)
                print(f"[merge] step {step}: {src_dir} -> {dst_dir}")
                _run_merge_fsdp(src_dir=src_dir, dst_dir=dst_dir)

            if not _is_hf_model_dir(dst_dir):
                raise RuntimeError(f"Merge completed but HF files not detected at: {dst_dir}")

        # upload (unless merge_only)
        if not job.merge_only:
            path_in_repo = job.path_layout.format(step=step, which=job.which, merged_name=merged_name)
            commit_message = f"{job.commit_prefix} step {step} ({job.which})"
            print(f"[upload] {dst_dir} -> {job.repo_id}:{path_in_repo}")
            _upload_dir(
                hf_dir=dst_dir,
                repo_id=job.repo_id,
                path_in_repo=path_in_repo,
                commit_message=commit_message,
                revision=job.revision,
                token=job.token,
                ignore_patterns=ignore_patterns,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jobs",
        type=str,
        required=True,
        help="Path to JSONL manifest; one job per line (see example below).",
    )
    ap.add_argument(
        "--token",
        type=str,
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"),
        help="HF token (overridden by per-job token if provided).",
    )
    args = ap.parse_args()

    jobs_path = Path(args.jobs).expanduser().resolve()
    jobs = load_jobs_jsonl(jobs_path, default_token=args.token)

    for job in jobs:
        run_job(job)


if __name__ == "__main__":
    main()
