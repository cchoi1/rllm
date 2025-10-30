#!/usr/bin/env bash
# Resubmit on SLURM PREEMPTED or TIMEOUT; exit on COMPLETED; stop otherwise.
set -euo pipefail

JOB_SCRIPT="${1:-deepcoder_1.5b_broadcast_multiturn.sh}"

# --- Config -------------------------------------------------------------------
export RUN_DIR="${RUN_DIR:-/scratch/m000123/context_manager_caroline/rllm/runs/multiturn-broadcast}"
CKPT_DIR="$RUN_DIR/checkpoints"

# Structured checkpoint root and experiment name (adjust if needed)
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$HOME/rllm/checkpoints/rllm-deepcoder}"
EXP_NAME="${EXP_NAME:-multiturn-deepcoder1.5b-broadcast-4steps-marlowe}"

SLEEP_SECS="${SLEEP_SECS:-300}"       # polling interval
MAX_RESTARTS="${MAX_RESTARTS:-100}"  # safety cap
mkdir -p "$CKPT_DIR"

log() { echo "[$(date +'%F %T')] $*"; }

# --- Checkpoint discovery ------------------------------------------------------
find_latest_structured_ckpt() {
  local base="$CHECKPOINT_ROOT/$EXP_NAME"
  [[ -d "$base" ]] || { echo ""; return; }
  local latest=""
  latest=$(ls -1d "$base"/global_step_* 2>/dev/null | awk -F'_' '
    { n=$NF; if (n ~ /^[0-9]+$/) { print n, $0 } }
  ' | sort -k1,1n | awk '{print $2}' | tail -1 || true)
  [[ -n "$latest" && -d "$latest" ]] && { echo "$latest"; return; }
  latest=$(ls -1dt "$base"/global_step_* 2>/dev/null | head -1 || true)
  [[ -n "$latest" && -d "$latest" ]] && echo "$latest" || echo ""
}

find_latest_generic_ckpt() {
  local d="$CKPT_DIR"; local latest=""
  if compgen -G "$d/*" >/dev/null; then
    latest=$(
      {
        find "$d" -maxdepth 1 -type d -name 'global_step_*' -printf '%T@ %p\n' 2>/dev/null
        find "$d" -maxdepth 1 -type f \
          \( -name '*step*.pt' -o -name '*epoch*.pt' -o -name 'checkpoint*.pt' -o -name '*.bin' -o -name 'state.pt' \) \
          -printf '%T@ %p\n' 2>/dev/null
        find "$d" -maxdepth 1 -type d \
          \( -name 'checkpoint*' -o -name 'epoch-*' -o -name 'step-*' \) -printf '%T@ %p\n' 2>/dev/null
        while IFS= read -r line; do
          p="${line#* }"
          if [[ -f "$p/trainer_state.json" || -f "$p/metadata.json" || -f "$p/state.pt" ]]; then
            printf '%s %s\n' "$(stat -c %Y "$p")" "$p"
          fi
        done < <(find "$d" -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null)
      } | sort -n | tail -1 | awk '{ $1=""; sub(/^ /,""); print }'
    )
  fi
  echo "$latest"
}

build_resume_flags() {
  local ckpt_path="$1"
  if [[ -n "$ckpt_path" ]]; then
    echo "++trainer.resume_mode=resume_path ++trainer.resume_from_path=\"$ckpt_path\""
  else
    echo ""
  fi
}

# --- SLURM helpers -------------------------------------------------------------
submit_once() {
  local extra="$1"
  sbatch --export=ALL,RUN_DIR,EXTRA_TRAIN_ARGS="${extra}" --parsable "$JOB_SCRIPT"
}

get_state() {
  local jid="$1"
  local st
  st=$(squeue -j "$jid" -h -o "%T" 2>/dev/null || true)
  if [[ -n "$st" ]]; then echo "$st"; return; fi
  st=$(sacct -j "$jid" --format=State -n -X -P 2>/dev/null | head -1 | cut -d'|' -f1 || true)
  echo "${st:-UNKNOWN}"
}

normalize_state() {
  echo "$1" | sed 's/[ (\/].*$//' | tr '[:lower:]' '[:upper:]'
}

trap 'log "Interrupted; exiting watcher."; exit 130' INT TERM

# --- Main loop: submit, then resubmit on PREEMPTED or TIMEOUT ------------------
restarts=0
while :; do
  latest_ckpt="$(find_latest_structured_ckpt)"
  [[ -z "$latest_ckpt" ]] && latest_ckpt="$(find_latest_generic_ckpt)"
  extra_args="$(build_resume_flags "${latest_ckpt:-}")"

  if [[ -n "${latest_ckpt:-}" ]]; then
    log "Resuming from: $latest_ckpt"
  else
    log "No checkpoint found; starting fresh."
  fi

  jid="$(submit_once "$extra_args")"
  log "Submitted job: $jid"

  while :; do
    state_raw="$(get_state "$jid")"
    state="$(normalize_state "$state_raw")"
    log "Job $jid state: $state_raw"

    case "$state" in
      PENDING|CONFIGURING|RUNNING|COMPLETING|RESIZING)
        sleep "$SLEEP_SECS"
        ;;
      COMPLETED)
        log "Job $jid completed. Exiting."
        exit 0
        ;;
      PREEMPTED|TIMEOUT)
        ((restarts+=1))
        if (( restarts > MAX_RESTARTS )); then
          log "Hit MAX_RESTARTS=$MAX_RESTARTS. Exiting."
          exit 2
        fi
        log "Job $jid ended with $state. Resubmitting (attempt $restarts/$MAX_RESTARTS)."
        break  # resubmit outer loop
        ;;
      CANCELLED|FAILED|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|OOM|UNKNOWN|"")
        log "Job $jid ended with $state. Not resubmitting."
        exit 1
        ;;
    esac
  done
done

