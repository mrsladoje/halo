#!/usr/bin/env bash
# Guard loop for Phase 4 HF jobs: every INTERVAL s (default 120), for each job id given, print its stage and log size,
# and append the job's latest progress lines to <dir>/<id>.log. Stops when no job is RUNNING/SCHEDULING, or after
# MAX_MIN minutes (required: no waiter without a timeout). A RUNNING job whose log did not grow over two checks is
# reported as STALLED (the caller decides; nothing is cancelled here).
#   MAX_MIN=180 OUTDIR=<dir> hf_guard.sh <job id> [<job id> ...]
set -uo pipefail
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
MAX_MIN=${MAX_MIN:?MAX_MIN}
INTERVAL=${INTERVAL:-120}
OUTDIR=${OUTDIR:-/Users/admin/Projects/white/data/phase4/hf/guard}
mkdir -p "$OUTDIR"
declare -a PREV STALE
end=$(( $(date +%s) + MAX_MIN * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  live=0; i=0
  for id in "$@"; do
    st=$("$HF" jobs inspect "$id" 2>/dev/null | grep -oE "'stage': '[A-Z_]+'" | head -1 | cut -d"'" -f4)
    st=${st:-UNKNOWN}
    "$HF" jobs logs "$id" > "$OUTDIR/$id.log" 2>/dev/null || true
    n=$(wc -c < "$OUTDIR/$id.log" | tr -d ' ')
    case "$st" in RUNNING|SCHEDULING) live=1 ;; esac
    flag=
    if [ "$st" = RUNNING ] && [ "${PREV[$i]:-0}" = "$n" ]; then STALE[$i]=$(( ${STALE[$i]:-0} + 1 )); else STALE[$i]=0; fi
    [ "${STALE[$i]}" -ge 2 ] && flag=" STALLED"
    PREV[$i]=$n
    last=$(grep -E "STEP |STEP1_|STAGE2|SFT_|G2_|SERVER_|TRAIN_|GRPO_|HALO_JOB|Traceback|Error|RC " "$OUTDIR/$id.log" | tail -1 | cut -c1-160)
    echo "$(date +%T) $id $st log=${n}B$flag | $last"
    i=$((i + 1))
  done
  [ $live = 1 ] || { echo "$(date +%T) no live job; guard ends"; exit 0; }
  sleep "$INTERVAL"
done
echo "$(date +%T) guard timeout after $MAX_MIN min"
