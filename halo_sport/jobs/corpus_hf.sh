#!/usr/bin/env bash
# The training corpus (PRD §6.2, §6.4) on Hugging Face Jobs CPU: SHARDS shards in SHARDS parallel jobs, then a local
# merge (balance, checks, manifest). Every shard labels a disjoint job subset (generate_dataset --shard i --shards n).
#
#   halo_sport/jobs/corpus_hf.sh submit   # DRY RUN BY DEFAULT (prints each job spec); SUBMIT=1 submits paid jobs
#   halo_sport/jobs/corpus_hf.sh status   # the corpus jobs of RUN: shards written so far
#   halo_sport/jobs/corpus_hf.sh merge    # after every job ends: pull the shards, merge into $LOCAL/merged
#
# The code is the committed working tree: submit refuses uncommitted changes under halo_sport/ and records HEAD as
# the engine commit. The data is the 18 calibration matches only (halo_sport/jobs/corpus_data.py), synced to the
# private bucket $DATA_BUCKET on SUBMIT=1 (no change, no upload).
set -euo pipefail

STAGE=${1:?stage: submit, status or merge}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
NS=${HF_NAMESPACE:-mrsladoje}
cd "$(git rev-parse --show-toplevel)"
COMMIT=$(git rev-parse HEAD)
RUN=${RUN:-corpus-${COMMIT:0:8}}
SHARDS=${SHARDS:-32}
FLAVOR=${FLAVOR:-cpu-upgrade}  # 8 vCPU, 32 GB, $0.03/h (hf jobs hardware)
WORKERS=${WORKERS:-8}
MOMENTS=${MOMENTS:-1000000}      # every calibration moment (kicks and carries of every real pass and shot); each is labelled with its mirror
SEED=${SEED:-1}
TIMEOUT=${TIMEOUT:-4h}
IMAGE=${IMAGE:-python:3.13-slim}
NUMPY=${NUMPY:-numpy==2.5.5}   # the local halo-movement venv's numpy; halo_sport needs nothing else
BUCKET=hf://buckets/$NS/halo-runs  # private
DATA_BUCKET=$BUCKET/corpus-data
LOCAL=${LOCAL:-$HOME/Projects/white/data/corpus/$RUN}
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
      # One mount of the private bucket: the data at /bucket/corpus-data, the shard output (and its progress.txt,
      # readable while the job runs) at /bucket/corpus/$RUN/shard_$i.
      "$HF" jobs run "$MODE" --name "$RUN-s$i" --flavor "$FLAVOR" --timeout "$TIMEOUT" --label "corpus=$RUN" \
        -e HALO_SPORT_DATA=/bucket/corpus-data -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
        -v ./halo_sport:/workspace/halo_sport:ro -v "$BUCKET:/bucket" \
        "$IMAGE" -- bash -c "set -euo pipefail
          pip install -q --root-user-action=ignore '$NUMPY'
          cd /workspace
          python -m halo_sport.generate_dataset --out /bucket/corpus/$RUN/shard_$i --moments $MOMENTS --seed $SEED \
            --workers $WORKERS --shard $i --shards $SHARDS --engine-commit $COMMIT > /tmp/shard.log
          cat /bucket/corpus/$RUN/shard_$i/shard.json"
    done
    [ "$MODE" = --dry-run ] && echo "dry run: nothing submitted. SUBMIT=1 $0 submit submits $SHARDS x $FLAVOR jobs." >&2
    ;;
  status)
    "$HF" jobs ps -a --label "corpus=$RUN"
    echo "shards written: $("$HF" buckets list "$BUCKET/corpus/$RUN" -R 2>/dev/null | grep -c shard.json || true) of $SHARDS"
    ;;
  merge)
    mkdir -p "$LOCAL"
    "$HF" buckets sync "$BUCKET/corpus/$RUN" "$LOCAL" --format quiet
    "$PY" -m halo_sport.generate_dataset --merge "$LOCAL"/shard_* --out "$LOCAL/merged" > "$LOCAL/merged.log"
    echo "corpus: $LOCAL/merged/rows.jsonl (manifest: $LOCAL/merged/manifest.json)"
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
