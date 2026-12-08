#!/usr/bin/env bash
# The training corpus (PRD §6.2, §6.4) on this Mac: SHARDS shards one after another, each over WORKERS processes, then
# the merge (balance, checks, manifest). A shard with a shard.json is done, so a stopped run resumes where it stopped.
#
#   halo_sport/jobs/corpus_local.sh          # every calibration moment and its mirror, 14 workers
#   MOMENTS=500 halo_sport/jobs/corpus_local.sh
set -euo pipefail

PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
cd "$(git rev-parse --show-toplevel)"
COMMIT=$(git rev-parse HEAD)
RUN=${RUN:-corpus-${COMMIT:0:8}}
SHARDS=${SHARDS:-8}
WORKERS=${WORKERS:-14}
MOMENTS=${MOMENTS:-1000000}  # every calibration moment (kicks and carries of every real pass and shot); each is labelled with its mirror
SEED=${SEED:-1}
OUT=${OUT:-$HOME/Projects/white/data/corpus/$RUN}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ -n "$(git status --porcelain -- halo_sport)" ]; then
  echo "uncommitted changes under halo_sport/: commit first, so the manifest's engine commit is the code" >&2
  exit 1
fi
mkdir -p "$OUT"
for ((i = 0; i < SHARDS; i++)); do
  [ -f "$OUT/shard_$i/shard.json" ] && continue
  mkdir -p "$OUT/shard_$i"
  echo "$(date +%T) shard $i of $SHARDS" | tee -a "$OUT/run.log"
  "$PY" -m halo_sport.generate_dataset --out "$OUT/shard_$i" --moments "$MOMENTS" --seed "$SEED" --workers "$WORKERS" \
    --shard "$i" --shards "$SHARDS" > "$OUT/shard_$i.log"
done
"$PY" -m halo_sport.generate_dataset --merge "$OUT"/shard_* --out "$OUT/merged" > "$OUT/merged.log"
echo "$(date +%T) corpus: $OUT/merged/rows.jsonl (manifest: $OUT/merged/manifest.json)" | tee -a "$OUT/run.log"
