#!/usr/bin/env bash
# Gate 1a check 11, the shot-best share (PRD §6.1), on Hugging Face Jobs CPU: SHARDS shards label disjoint interleaved
# slices of the first PREFIX jobs of the fixed order (shot_best_check --shard i --shards n), then a local merge puts
# them back in order, truncates at the 1,500th shot-offering decision, runs the always-shoot test and the real-shot
# diagnostic, and writes the record (shot_best.json, check_11.json).
#
#   halo_sport/jobs/check11_hf.sh submit   # DRY RUN BY DEFAULT (prints each job spec); SUBMIT=1 submits paid jobs
#   halo_sport/jobs/check11_hf.sh status   # the jobs of RUN: shards written so far
#   halo_sport/jobs/check11_hf.sh merge    # after every job ends, from a clean checkout of the same commit
#
# The code is the committed working tree: submit refuses uncommitted changes under halo_sport/ and records HEAD as
# the engine commit; the merge refuses shards of another commit. The data is the 18 calibration matches only
# (halo_sport/jobs/corpus_data.py), synced to the private bucket $DATA_BUCKET on SUBMIT=1 (no change, no upload).
set -euo pipefail

STAGE=${1:?stage: submit, status or merge}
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

case "$STAGE" in
  submit)
    MODE=--dry-run
    if [ "${SUBMIT:-0}" = 1 ]; then
      MODE=--detach
      if [ -n "$(git status --porcelain -- halo_sport)" ]; then
        echo "uncommitted changes under halo_sport/: commit first, the jobs run the working tree as $COMMIT" >&2
        exit 1
      fi
      "$PY" -m halo_sport.jobs.corpus_data --out "$STAGE_DIR"
      "$HF" buckets sync "$STAGE_DIR" "$DATA_BUCKET" --format quiet
    fi
    for ((i = 0; i < SHARDS; i++)); do
      "$HF" jobs run "$MODE" --name "$RUN-s$i" --flavor "$FLAVOR" --timeout "$TIMEOUT" --label "check11=$RUN" \
        -e HALO_SPORT_DATA=/bucket/corpus-data -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
        -v ./halo_sport:/workspace/halo_sport:ro -v "$BUCKET:/bucket" \
        "$IMAGE" -- bash -c "set -euo pipefail
          pip install -q --root-user-action=ignore '$NUMPY'
          cd /workspace
          python -m halo_sport.shot_best_check --shard $i --shards $SHARDS --prefix $PREFIX --seed $SEED \
            --workers $WORKERS --engine-commit $COMMIT --out /bucket/check11/$RUN/shard_$i"
    done
    echo "RUN=$RUN" >&2
    [ "$MODE" = --dry-run ] && echo "dry run: nothing submitted. SUBMIT=1 $0 submit submits $SHARDS x $FLAVOR jobs." >&2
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
