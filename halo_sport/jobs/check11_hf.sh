#!/usr/bin/env bash
# Gate 1a check 11, the shot-best share (PRD §6.1), on Hugging Face Jobs CPU: SHARDS shards label disjoint interleaved
# slices of the first PREFIX jobs of the fixed order (shot_best_check --shard i --shards n), then a local merge puts
# them back in order, truncates at the 1,500th shot-offering decision, runs the always-shoot test and the real-shot
# diagnostic, and writes the record (shot_best.json, check_11.json).
#
#   halo_sport/jobs/check11_hf.sh submit   # DRY RUN BY DEFAULT (prints each job spec); SUBMIT=1 submits paid jobs
#   halo_sport/jobs/check11_hf.sh status   # the jobs of RUN: shards written so far
#   halo_sport/jobs/check11_hf.sh merge    # after every job ends, from a clean checkout of the same commit
#   halo_sport/jobs/check11_hf.sh watch [--once] [--no-retry]  # hf_watch.py: resubmits shards killed by infrastructure
#   halo_sport/jobs/check11_hf.sh retry <RUN-sI-rK>             # resubmit shard I alone, identical spec (SUBMIT=1)
#
# SUBMIT=1 submit records the run (run.env) and a snapshot of halo_sport/ under $LOCAL/_launch, mounts the snapshot,
# and starts `watch` in the background (nohup, log $LOCAL/_launch/watch.log). retry reuses the recorded spec and
# snapshot, so a retried shard runs the same commit, image, volumes, env and timeout, and writes only its own
# shard_I dir (cleared first); the merge refuses missing or repeated jobs. watch without SUBMIT=1 is read only.
#
# The code is the committed working tree: submit refuses uncommitted changes under halo_sport/ and records HEAD as
# the engine commit; the merge refuses shards of another commit. The data is the 18 calibration matches only
# (halo_sport/jobs/corpus_data.py), synced to the private bucket $DATA_BUCKET on SUBMIT=1 (no change, no upload).
set -euo pipefail

STAGE=${1:?stage: submit, status, merge, watch or retry}
shift
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
NS=${HF_NAMESPACE:-mrsladoje}
cd "$(git rev-parse --show-toplevel)"
COMMIT=$(git rev-parse HEAD)
RUN=${RUN:-check11-${COMMIT:0:8}-$(date +%m%d%H%M)}  # unique per submit; pass RUN=... to status and merge
SHARDS=${SHARDS:-32}
FLAVOR=${FLAVOR:-cpu-upgrade}  # 8 vCPU, 32 GB, $0.03/h (hf jobs hardware)
WORKERS=${WORKERS:-8}
PREFIX=${PREFIX:-20000}        # jobs of the fixed order; the merge refuses a prefix that offers fewer than DECISIONS shots
DECISIONS=${DECISIONS:-1500}
SEED=${SEED:-0}
TIMEOUT=${TIMEOUT:-2h}
IMAGE=${IMAGE:-python:3.13-slim}
NUMPY=${NUMPY:-numpy==2.5.5}   # the local halo-movement venv's numpy; halo_sport needs nothing else
BUCKET=hf://buckets/$NS/halo-runs  # private
DATA_BUCKET=$BUCKET/corpus-data
LOCAL=${LOCAL:-$HOME/Projects/white/data/cache/check11/$RUN}
STAGE_DIR=${STAGE_DIR:-$HOME/Projects/white/data/corpus/staged}  # hard links: no extra disk
LAUNCH=$LOCAL/_launch  # run.env, the halo_sport snapshot the jobs mount, watch.log, watch_status.json
SELF=$(pwd)/halo_sport/jobs/check11_hf.sh
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
CODE=./halo_sport

# The recorded spec of RUN (written by SUBMIT=1 submit): watch and retry use it instead of HEAD and the defaults.
load_run() {
  if [ -f "$LAUNCH/run.env" ]; then
    # shellcheck disable=SC1091
    source "$LAUNCH/run.env"
    CODE=$LAUNCH/code/halo_sport
  fi
}

# One shard job. It writes only /bucket/check11/$RUN/shard_$i, cleared first so a retry leaves nothing of the
# failed attempt.
submit_one() {
  local i=$1 name=$2
  "$HF" jobs run "$MODE" --name "$name" --flavor "$FLAVOR" --timeout "$TIMEOUT" --label "check11=$RUN" \
    -e HALO_SPORT_DATA=/bucket/corpus-data -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$CODE:/workspace/halo_sport:ro" -v "$BUCKET:/bucket" \
    "$IMAGE" -- bash -c "set -euo pipefail
      test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
      test -d /bucket/corpus-data || { echo 'bucket not mounted at /bucket' >&2; exit 97; }
      pip install -q --root-user-action=ignore '$NUMPY'
      cd /workspace
      rm -rf /bucket/check11/$RUN/shard_$i
      python -m halo_sport.shot_best_check --shard $i --shards $SHARDS --prefix $PREFIX --seed $SEED \
        --workers $WORKERS --engine-commit $COMMIT --out /bucket/check11/$RUN/shard_$i"
}

case "$STAGE" in
  submit)
    if [ "$MODE" = --detach ]; then
      if [ -n "$(git status --porcelain -- halo_sport)" ]; then
        echo "uncommitted changes under halo_sport/: commit first, the jobs run the working tree as $COMMIT" >&2
        exit 1
      fi
      "$PY" -m halo_sport.jobs.corpus_data --out "$STAGE_DIR"
      "$HF" buckets sync "$STAGE_DIR" "$DATA_BUCKET" --format quiet
      mkdir -p "$LAUNCH/code"
      rsync -a --delete ./halo_sport/ "$LAUNCH/code/halo_sport/"
      CODE=$LAUNCH/code/halo_sport
      printf '%s\n' "RUN=$RUN" "COMMIT=$COMMIT" "SHARDS=$SHARDS" "FLAVOR=$FLAVOR" "WORKERS=$WORKERS" \
        "PREFIX=$PREFIX" "DECISIONS=$DECISIONS" "SEED=$SEED" "TIMEOUT=$TIMEOUT" "IMAGE=$IMAGE" "NUMPY=$NUMPY" \
        "SUBMITTED_AT=$(date -u -v-10M +%Y-%m-%dT%H:%M:%S)" > "$LAUNCH/run.env"
    fi
    for ((i = 0; i < SHARDS; i++)); do
      submit_one "$i" "$RUN-s$i"
    done
    echo "RUN=$RUN" >&2
    if [ "$MODE" = --dry-run ]; then
      echo "dry run: nothing submitted. SUBMIT=1 $0 submit submits $SHARDS x $FLAVOR jobs." >&2
    else
      RUN=$RUN nohup "$SELF" watch > "$LAUNCH/watch.log" 2>&1 &
      echo "watcher: PID $! log $LAUNCH/watch.log status $LAUNCH/watch_status.json" >&2
    fi
    ;;
  retry)
    NAME=${1:?retry <job name>, e.g. $RUN-s7-r1}
    [ -f "$LAUNCH/run.env" ] || { echo "no $LAUNCH/run.env: RUN=$RUN was not submitted by this launcher" >&2; exit 1; }
    load_run
    [ -f "$CODE/__init__.py" ] || { echo "no halo_sport snapshot at $CODE" >&2; exit 1; }
    BASE=$NAME
    while [[ "$BASE" =~ ^(.+)-(r[0-9]+|retry(-?[0-9]+)?)$ ]]; do BASE=${BASH_REMATCH[1]}; done
    [[ "$BASE" =~ ^$RUN-s([0-9]+)$ ]] || { echo "$NAME is not a shard job of RUN=$RUN" >&2; exit 2; }
    i=${BASH_REMATCH[1]}
    [ "$i" -lt "$SHARDS" ] || { echo "shard $i >= SHARDS=$SHARDS" >&2; exit 2; }
    submit_one "$i" "$NAME"
    ;;
  watch)
    load_run
    ARGS=("$@")
    if [ "${SUBMIT:-0}" != 1 ] && [[ " ${ARGS[*]-} " != *" --no-retry "* ]]; then
      echo "watch without SUBMIT=1 is read only (--no-retry)" >&2
      ARGS+=(--no-retry)
    fi
    mkdir -p "$LAUNCH"
    NAMES=()
    for ((i = 0; i < SHARDS; i++)); do NAMES+=("$RUN-s$i"); done
    [ -n "${SUBMITTED_AT:-}" ] && ARGS+=(--since "$SUBMITTED_AT")
    export RUN SUBMIT=${SUBMIT:-0}
    exec "$PY" -m halo_sport.jobs.hf_watch --hf "$HF" --namespace "$NS" --label "check11=$RUN" --expect "${NAMES[@]}" \
      --retry-cmd "$SELF retry" --status-file "$LAUNCH/watch_status.json" ${ARGS[@]+"${ARGS[@]}"}
    ;;
  status)
    "$HF" jobs ps -a --label "check11=$RUN"
    echo "shards written: $("$HF" buckets list "$BUCKET/check11/$RUN" -R 2>/dev/null | grep -c shard.json || true) of $SHARDS"
    ;;
  merge)
    mkdir -p "$LOCAL"
    "$HF" buckets sync "$BUCKET/check11/$RUN" "$LOCAL" --format quiet
    "$PY" -m halo_sport.shot_best_check --merge "$LOCAL"/shard_* --decisions "$DECISIONS" --seed "$SEED" \
      --workers "$WORKERS" --out "$LOCAL/merged" 2>&1 | tee "$LOCAL/merged.log"
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
