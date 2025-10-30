#!/usr/bin/env bash
# Robust multi-job launcher (solver -> trainer) with loud diagnostics

set -xeuo pipefail
trap 'echo "[mc.sh] ERROR on line $LINENO: $BASH_COMMAND" >&2' ERR

# ------------ Config ------------
SOLVER_SCRIPT="${SOLVER_SCRIPT:-./deepcoder_solver.sh}"
TRAINER_SCRIPT="${TRAINER_SCRIPT:-./deepcoder_1.5b_mc.sh}"
ENDPOINT_FILE="${ENDPOINT_FILE:-/scratch/m000123/context_manager_caroline/rllm/sglang_endpoint.txt}"

SQUEUE_POLL_SECS="${SQUEUE_POLL_SECS:-10}"
SERVER_HEALTH_TIMEOUT="${SERVER_HEALTH_TIMEOUT:-600}"
SERVER_HEALTH_SLEEP="${SERVER_HEALTH_SLEEP:-6}"
CANCEL_SOLVER_WHEN_TRAINER_EXITS="${CANCEL_SOLVER_WHEN_TRAINER_EXITS:-1}"

# Make xtrace go to stdout even if redirected
exec 3>&1
export BASH_XTRACEFD=3

ts() { date +"%F %T"; }
job_state() { squeue -h -j "$1" -o %T 2>/dev/null || true; }
print_job_summary() {
  sacct -j "$1" --format=JobID,JobName,State,ExitCode,Elapsed,NodeList,ReqGRES,ReqMem 2>/dev/null || true
}

# ------------ Sanity checks ------------
echo "[mc.sh] $(ts) CWD=$PWD"
command -v sbatch 1>/dev/null
command -v squeue 1>/dev/null
command -v sacct 1>/dev/null
command -v curl 1>/dev/null

[[ -f "$SOLVER_SCRIPT" ]] || { echo "[mc.sh] Missing $SOLVER_SCRIPT" >&2; exit 10; }
[[ -f "$TRAINER_SCRIPT" ]] || { echo "[mc.sh] Missing $TRAINER_SCRIPT" >&2; exit 11; }
chmod +x "$SOLVER_SCRIPT" "$TRAINER_SCRIPT" || true

# ------------ Helpers ------------
wait_until_running() {
  local jid="$1" role="$2"
  echo "[mc.sh] $(ts) Waiting for $role $jid to be RUNNING ..."
  while true; do
    st="$(job_state "$jid")"
    case "$st" in
      RUNNING) echo "[mc.sh] $(ts) $role $jid is RUNNING"; return 0 ;;
      PENDING|CONFIGURING|COMPLETING)
        echo "[mc.sh] $(ts) $role $jid state=$st; sleep ${SQUEUE_POLL_SECS}s"; sleep "$SQUEUE_POLL_SECS" ;;
      "") echo "[mc.sh] $(ts) $role $jid vanished from squeue"; print_job_summary "$jid"; exit 2 ;;
      FAILED|CANCELLED|TIMEOUT)
        echo "[mc.sh] $(ts) $role $jid terminal state=$st before RUNNING"; print_job_summary "$jid"; exit 3 ;;
      *) echo "[mc.sh] $(ts) $role $jid unexpected state=$st"; print_job_summary "$jid"; exit 4 ;;
    esac
  done
}

wait_until_done() {
  local jid="$1" role="$2"
  echo "[mc.sh] $(ts) Waiting for $role $jid to finish ..."
  while true; do
    st="$(job_state "$jid")"
    [[ -z "$st" ]] && { echo "[mc.sh] $(ts) $role $jid finished"; print_job_summary "$jid"; return 0; }
    echo "[mc.sh] $(ts) $role $jid state=$st; sleep ${SQUEUE_POLL_SECS}s"; sleep "$SQUEUE_POLL_SECS"
  done
}

health_check_server() {
  local url="$1" dl=$(( $(date +%s) + SERVER_HEALTH_TIMEOUT )) i=0
  echo "[mc.sh] $(ts) Health-check $url"
  while (( $(date +%s) < dl )); do
    ((i++))
    if curl -fsS "${url%/}/models" >/dev/null 2>&1 || curl -fsS "${url%/}/v1/models" >/devnull 2>&1; then
      echo "[mc.sh] $(ts) Server healthy at $url"; return 0
    fi
    echo "[mc.sh] $(ts) Waiting for server (attempt $i) ..."; sleep "$SERVER_HEALTH_SLEEP"
  done
  echo "[mc.sh] $(ts) ERROR: Server not healthy within ${SERVER_HEALTH_TIMEOUT}s at $url"; return 1
}

# ------------ Launch: SOLVER first ------------
echo "[mc.sh] $(ts) Submitting solver: $SOLVER_SCRIPT"
SID="$(sbatch --parsable "$SOLVER_SCRIPT")"
echo "[mc.sh] $(ts) Server JobID: $SID"

wait_until_running "$SID" "Server"

# Wait for endpoint file
echo "[mc.sh] $(ts) Waiting for endpoint file: $ENDPOINT_FILE"
deadline=$(( $(date +%s) + SERVER_HEALTH_TIMEOUT ))
while [[ ! -s "$ENDPOINT_FILE" && $(date +%s) -lt $deadline ]]; do
  echo "[mc.sh] $(ts) Endpoint file not found; sleeping ${SERVER_HEALTH_SLEEP}s ..."
  sleep "$SERVER_HEALTH_SLEEP"
done
[[ -s "$ENDPOINT_FILE" ]] || { echo "[mc.sh] Endpoint file not created by server $SID"; print_job_summary "$SID"; exit 5; }

SGLANG_BASE_URL="$(cat "$ENDPOINT_FILE")"
echo "[mc.sh] $(ts) Discovered endpoint: $SGLANG_BASE_URL"

health_check_server "$SGLANG_BASE_URL" || { echo "[mc.sh] Server $SID failed health check"; print_job_summary "$SID"; exit 6; }

# ------------ Launch: TRAINER ------------
echo "[mc.sh] $(ts) Submitting trainer: $TRAINER_SCRIPT"
TID="$(sbatch --parsable "$TRAINER_SCRIPT")"
echo "[mc.sh] $(ts) Trainer JobID: $TID"

wait_until_running "$TID" "Trainer"
echo "[mc.sh] $(ts) Trainer is RUNNING. You can inspect logs via:"
echo "  scontrol show job $TID | egrep -i 'StdOut|StdErr'"

# ------------ Optional: wait and cleanup ------------
if [[ "$CANCEL_SOLVER_WHEN_TRAINER_EXITS" -eq 1 ]]; then
  wait_until_done "$TID" "Trainer"
  echo "[mc.sh] $(ts) Trainer finished; cancelling server $SID ..."
  scancel "$SID" 2>/dev/null || true
  print_job_summary "$SID"
fi

echo "[mc.sh] $(ts) Done."
