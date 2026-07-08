#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# Config (defaults; override via flags)
# ----------------------------
REMOTE_USER="cchoi1"
REMOTE_HOST="sc.stanford.edu"
REMOTE_BASE="/nlp/scr/cchoi1/rllm/checkpoints/rllm-agent"

LOCAL_BASE="/scratch/m000123/context_manager_caroline/sc_checkpoints"

INTERVAL_SEC=300          # check every 5 minutes
STALE_SEC=600             # 10 minutes since last save => stale
MAXDEPTH=4                # how deep to search *for checkpoint dirs* under each experiment

DELETE_REMOTE=1           # delete remote checkpoint dirs after successful transfer
DRY_RUN=0                 # print actions only
ONCE=0                    # run once then exit

# If set to 1, SSH will NEVER prompt (won't hang), but requires SSH keys.
BATCH_MODE=0

LOCKFILE="${LOCAL_BASE}/.sync_sc_ckpts.lock"
LOGFILE="${LOCAL_BASE}/sync_sc_ckpts.log"

# ----------------------------
# SSH multiplexing (prompts at most once per run)
# ----------------------------
CONTROL_DIR="$HOME/.ssh/cm"
mkdir -p "$CONTROL_DIR"
chmod 700 "$CONTROL_DIR"
CONTROL_PATH="$CONTROL_DIR/%r@%h:%p"

SSH_OPTS=(
  -o ControlMaster=auto
  -o ControlPersist=10m
  -o ControlPath="$CONTROL_PATH"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=2
  -o ConnectTimeout=10
)

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*" | tee -a "$LOGFILE" >&2; }
have_cmd() { command -v "$1" >/dev/null 2>&1; }

usage() {
  cat >&2 <<EOF
Usage: $(basename "$0") [options]

Options:
  --remote-user USER
  --remote-host HOST
  --remote-base PATH
  --local-base PATH
  --interval-sec N
  --stale-sec N
  --maxdepth N
  --no-delete
  --dry-run
  --once
  --batch-mode            (no password prompts; requires SSH keys)
EOF
}

ssh_cmd() {
  # Usage: ssh_cmd "remote command..."
  local cmd="$1"
  local extra=()
  if (( BATCH_MODE )); then
    extra=(-o BatchMode=yes)
  fi
  ssh "${SSH_OPTS[@]}" "${extra[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "$cmd"
}

rsync_rsh_str() {
  local rsh="ssh"
  for o in "${SSH_OPTS[@]}"; do rsh+=" $o"; done
  if (( BATCH_MODE )); then rsh+=" -o BatchMode=yes"; fi
  printf "%s" "$rsh"
}

# Copy a remote directory into a local directory (copies the directory itself).
transfer_dir() {
  local remote_path="$1"
  local local_parent="$2"
  mkdir -p "$local_parent"

  if have_cmd rsync; then
    local rsh
    rsh="$(rsync_rsh_str)"
    if (( DRY_RUN )); then
      log "[DRY RUN] rsync -aH --progress -e \"$rsh\" ${REMOTE_USER}@${REMOTE_HOST}:\"$remote_path\" \"$local_parent/\""
    else
      rsync -aH --partial --info=progress2 -e "$rsh" \
        "${REMOTE_USER}@${REMOTE_HOST}:$remote_path" \
        "$local_parent/"
    fi
  else
    if (( DRY_RUN )); then
      log "[DRY RUN] scp -r ${REMOTE_USER}@${REMOTE_HOST}:\"$remote_path\" \"$local_parent/\""
    else
      scp -r "${REMOTE_USER}@${REMOTE_HOST}:$remote_path" "$local_parent/"
    fi
  fi
}

# Copy a single remote file into a local directory.
transfer_file() {
  local remote_file="$1"
  local local_dir="$2"
  mkdir -p "$local_dir"

  if have_cmd rsync; then
    local rsh
    rsh="$(rsync_rsh_str)"
    if (( DRY_RUN )); then
      log "[DRY RUN] rsync -a --progress -e \"$rsh\" ${REMOTE_USER}@${REMOTE_HOST}:\"$remote_file\" \"$local_dir/\""
    else
      rsync -a --info=progress2 -e "$rsh" \
        "${REMOTE_USER}@${REMOTE_HOST}:$remote_file" \
        "$local_dir/"
    fi
  else
    if (( DRY_RUN )); then
      log "[DRY RUN] scp ${REMOTE_USER}@${REMOTE_HOST}:\"$remote_file\" \"$local_dir/\""
    else
      scp "${REMOTE_USER}@${REMOTE_HOST}:$remote_file" "$local_dir/"
    fi
  fi
}

remote_rm_rf() {
  local remote_path="$1"
  if [[ "$remote_path" != "$REMOTE_BASE/"* ]]; then
    log "Refusing to delete outside REMOTE_BASE: $remote_path"
    return 1
  fi

  if (( DRY_RUN )); then
    log "[DRY RUN] ssh rm -rf -- \"$remote_path\""
  else
    ssh_cmd "rm -rf -- '$remote_path'"
  fi
}

# Portable experiment listing
remote_list_experiments() {
  ssh_cmd "
    set -e
    cd '$REMOTE_BASE' 2>/dev/null || exit 0
    for x in *; do
      [ -d \"\$x\" ] && printf '%s\n' \"\$x\"
    done | sort
  "
}

# Find last_checkpointed_iteration.txt (prefer top-level, fallback to search)
remote_find_iteration_file() {
  local exp="$1"
  ssh_cmd "
    f='$REMOTE_BASE/$exp/last_checkpointed_iteration.txt'
    if [ -f \"\$f\" ]; then
      echo \"\$f\"
    else
      find -L '$REMOTE_BASE/$exp' -maxdepth 6 -type f -name 'last_checkpointed_iteration.txt' -print 2>/dev/null | head -n 1
    fi
  "
}

remote_list_ckpt_dirs() {
  local exp="$1"
  ssh_cmd "find -L '$REMOTE_BASE/$exp' -maxdepth $MAXDEPTH -type d \\( \
              -name 'global_step_*' -o -name 'global_step-*' -o \
              -name 'checkpoint-*'  -o -name 'checkpoint_*'  -o \
              -name 'ckpt-*'        -o -name 'ckpt_*' \
            \\) -print 2>/dev/null | sort"
}

remote_newest_save_time_for_experiment() {
  local exp="$1"
  ssh_cmd "
    dirs=\$(find -L '$REMOTE_BASE/$exp' -maxdepth $MAXDEPTH -type d \\( \
              -name 'global_step_*' -o -name 'global_step-*' -o \
              -name 'checkpoint-*'  -o -name 'checkpoint_*'  -o \
              -name 'ckpt-*'        -o -name 'ckpt_*' \
            \\) -print 2>/dev/null);
    [ -z \"\$dirs\" ] && exit 0;
    find -L \$dirs -type f -printf '%T@\\n' 2>/dev/null | sort -nr | head -n 1 | awk '{printf \"%.0f\", \$1}'
  "
}

process_experiment() {
  local exp="$1"
  log "Processing experiment: $exp"

  local local_exp_dir="${LOCAL_BASE}/${exp}"
  mkdir -p "$local_exp_dir"

  # ✅ Always try to copy last_checkpointed_iteration.txt (even if no ckpt dirs)
  local iter_file
  iter_file="$(remote_find_iteration_file "$exp" 2>/dev/null || true)"
  if [[ -n "$iter_file" ]]; then
    log "  Copy iteration file: $iter_file -> $local_exp_dir/"
    transfer_file "$iter_file" "$local_exp_dir"
  else
    log "  No last_checkpointed_iteration.txt found."
  fi

  local ckpt_dirs
  ckpt_dirs="$(remote_list_ckpt_dirs "$exp" 2>/dev/null || true)"
  local ckpt_count
  ckpt_count="$(echo "$ckpt_dirs" | sed '/^$/d' | wc -l | tr -d ' ' || true)"
  log "  Found checkpoint dirs: ${ckpt_count}"

  if [[ -z "$ckpt_count" || "$ckpt_count" == "0" ]]; then
    log "  No checkpoint dirs found. Skipping checkpoint transfer/delete."
    return 0
  fi

  local newest_save
  newest_save="$(remote_newest_save_time_for_experiment "$exp" 2>/dev/null || true)"

  if [[ -z "$newest_save" || "$newest_save" == "0" ]]; then
    log "  No checkpoint files found under checkpoint dirs. Skipping."
    return 0
  fi

  local now age
  now="$(date +%s)"
  age=$(( now - newest_save ))
  log "  Newest checkpoint file mtime=${newest_save} age=${age}s (STALE_SEC=${STALE_SEC}s)"

  if (( age < STALE_SEC )); then
    log "  Not stale; will NOT transfer/delete checkpoints."
    return 0
  fi

  log "  STALE (>= ${STALE_SEC}s). Transferring ALL checkpoint dirs, then deleting them on remote."

  while IFS= read -r remote_ckpt; do
    [[ -z "$remote_ckpt" ]] && continue
    local base
    base="$(basename "$remote_ckpt")"

    log "  Transfer: $remote_ckpt  ->  $local_exp_dir/"
    transfer_dir "$remote_ckpt" "$local_exp_dir"

    if (( ! DRY_RUN )); then
      if [[ ! -d "${local_exp_dir}/${base}" ]]; then
        log "  ERROR: local dir missing after transfer: ${local_exp_dir}/${base} (skip delete)"
        continue
      fi
    fi

    if (( DELETE_REMOTE )); then
      log "  Delete remote checkpoint dir: $remote_ckpt"
      remote_rm_rf "$remote_ckpt"
    else
      log "  Remote delete disabled; keeping: $remote_ckpt"
    fi
  done <<<"$ckpt_dirs"
}

# ----------------------------
# Arg parsing
# ----------------------------
while (( $# )); do
  case "$1" in
    --remote-user) REMOTE_USER="$2"; shift 2;;
    --remote-host) REMOTE_HOST="$2"; shift 2;;
    --remote-base) REMOTE_BASE="$2"; shift 2;;
    --local-base)
      LOCAL_BASE="$2"
      LOGFILE="${LOCAL_BASE}/sync_sc_ckpts.log"
      LOCKFILE="${LOCAL_BASE}/.sync_sc_ckpts.lock"
      shift 2
      ;;
    --interval-sec) INTERVAL_SEC="$2"; shift 2;;
    --stale-sec) STALE_SEC="$2"; shift 2;;
    --maxdepth) MAXDEPTH="$2"; shift 2;;
    --no-delete) DELETE_REMOTE=0; shift;;
    --dry-run) DRY_RUN=1; shift;;
    --once) ONCE=1; shift;;
    --batch-mode) BATCH_MODE=1; shift;;
    -h|--help) usage; exit 0;;
    *) log "Unknown arg: $1"; usage; exit 1;;
  esac
done

mkdir -p "$LOCAL_BASE"

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  log "Another sync is running (lock: $LOCKFILE). Exiting."
  exit 0
fi

log "=== sc checkpoint sync (ALL experiments) starting ==="
log "REMOTE=${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_BASE}"
log "LOCAL=$LOCAL_BASE"
log "INTERVAL_SEC=$INTERVAL_SEC STALE_SEC=$STALE_SEC MAXDEPTH=$MAXDEPTH DELETE_REMOTE=$DELETE_REMOTE DRY_RUN=$DRY_RUN ONCE=$ONCE BATCH_MODE=$BATCH_MODE"

# Prime SSH (prompts at most once per run). Skip in dry-run.
if (( ! DRY_RUN )); then
  if ! ssh_cmd "true" >/dev/null 2>&1; then
    log "ERROR: SSH connection/auth failed."
    if (( BATCH_MODE )); then
      log "  You used --batch-mode which disables password prompts. Set up SSH keys or remove --batch-mode."
    fi
    exit 1
  fi
else
  log "[DRY RUN] (Not priming SSH; remote commands may still prompt if no active connection)"
fi

while true; do
  mapfile -t exps < <(remote_list_experiments 2>/dev/null || true)
  log "Found ${#exps[@]} experiment dirs under $REMOTE_BASE"

  for exp in "${exps[@]}"; do
    [[ -z "$exp" ]] && continue
    if ! process_experiment "$exp"; then
      log "ERROR: processing failed for experiment: $exp (continuing)"
    fi
  done

  if (( ONCE )); then
    log "=== done (once) ==="
    exit 0
  fi

  log "Sleeping ${INTERVAL_SEC}s..."
  sleep "$INTERVAL_SEC"
done

