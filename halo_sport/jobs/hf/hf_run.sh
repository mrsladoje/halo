#!/usr/bin/env bash
# Phase 4 on Hugging Face Jobs: run one job body (a bash script in the style of halo_sport/jobs/modal/*.sh, which writes
# its small result files under $HALO_OUT) inside an exact Halo image on HF Jobs. Modal credits ran out on Dec 9; this
# replaces modal_runner.py with the same container layout:
#   /workspace/halo_sport, /workspace/jinja-templates   code snapshot (frozen at submit, read-only)
#   /job/job.sh                                          the job body
#   MOUNTS="local:remote,..."                            inputs (read-only; never weights)
#   HALO_OUT=/tmp/out/<run id> (container disk) -> at the end hf://buckets/$NS/halo-runs/p4/<run id>/out.tgz
# Weights never go through the bucket: adapters go to private model repos with hub_sync (upload, list, SHA-256, seal).
#
#   NAME=<name> TIMEOUT_MIN=<n> [FLAVOR=h200] [IMAGE=train|vllm] [MOUNTS=...] [ENVS="K=V,..."] [LABEL=k=v]
#     [SUBMIT=1] HF_NAMESPACE=<your HF user or org> hf_run.sh <job.sh>
# Dry run by default (hf jobs run --dry-run: nothing submitted, no cost). SUBMIT=1 submits and records the job id,
# flavor and submit time in $LEDGER (spend ledger: halo_sport/jobs/hf/hf_spend.py).
# The body runs under `timeout` 3 minutes before the hard HF timeout, so _exit.txt and the outputs still get written.
set -euo pipefail
JOB=${1:?job body script}
NAME=${NAME:?NAME}
TIMEOUT_MIN=${TIMEOUT_MIN:?TIMEOUT_MIN: every GPU job needs a hard timeout}
FLAVOR=${FLAVOR:-h200}
IMAGE=${IMAGE:-train}
HF=${HF:-hf}
NS=${HF_NAMESPACE:?HF_NAMESPACE: the Hugging Face user or org that owns the run bucket}
BUCKET="hf://buckets/$NS/halo-runs"
ROOT=${HF_P4_ROOT:-${TMPDIR:-/tmp}/halo_p4}
LEDGER=$ROOT/ledger.jsonl
case "$IMAGE" in
  train) IMG=public.ecr.aws/whitecircle/halo:hopper-1.3.0 ;;
  vllm) IMG=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 ;;
  *) echo "IMAGE must be train or vllm" >&2; exit 2 ;;
esac
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
RUN="$NAME-$(date +%m%d-%H%M%S)"
SNAP=$ROOT/_launch/$RUN
mkdir -p "$SNAP/job"
rsync -a --delete --exclude __pycache__ ./halo_sport/ "$SNAP/halo_sport/"
rsync -a --delete ./jinja-templates/ "$SNAP/jinja-templates/"
cp "$JOB" "$SNAP/job/job.sh"
! grep -n "__[A-Z_]*__" "$SNAP/job/job.sh" | grep -v "s|__[A-Z_]*__|" || { echo "unfilled placeholder in $JOB" >&2; exit 2; }
DIRTY=$(git status --porcelain -- halo_sport jinja-templates | grep -v '^??' || true)
printf '%s\n' "RUN=$RUN" "REPO_COMMIT=$(git rev-parse HEAD)" "DIRTY=$( [ -n "$DIRTY" ] && echo yes || echo no )" \
  "FLAVOR=$FLAVOR" "IMAGE=$IMG" "TIMEOUT_MIN=$TIMEOUT_MIN" "MOUNTS=${MOUNTS:-}" > "$SNAP/run.env"
VOLS=(-v "$SNAP/halo_sport:/workspace/halo_sport:ro" -v "$SNAP/jinja-templates:/workspace/jinja-templates:ro"
      -v "$SNAP/job:/job:ro" -v "$BUCKET:/outputs")
IFS=',' read -ra MS <<< "${MOUNTS:-}"
for m in ${MS[@]+"${MS[@]}"}; do
  [ -n "$m" ] || continue
  [ -d "${m%%:*}" ] || { echo "mount source ${m%%:*} is not a directory" >&2; exit 2; }
  VOLS+=(-v "$m:ro")
done
ENV_ARGS=(-e HF_HOME=/tmp/hf -e PYTHONUNBUFFERED=1 -e HALO_RUN="$RUN" -e HALO_OUT="/tmp/out/$RUN")
IFS=',' read -ra ES <<< "${ENVS:-}"
for e in ${ES[@]+"${ES[@]}"}; do [ -n "$e" ] && ENV_ARGS+=(-e "$e"); done
SOFT=$(( TIMEOUT_MIN - 4 ))
# HALO_OUT is on the container disk; at the end one tarball goes to the bucket with `hf buckets cp` (the bucket mount
# dropped every large file of two Gate 1d jobs on Dec 8), and the small files are copied to the mount as well.
CMD="mkdir -p /tmp/out/$RUN /outputs/p4/$RUN; cd /workspace; echo HALO_JOB_START run=$RUN \$(date +%T); nvidia-smi -L || true
timeout --signal=TERM --kill-after=60 ${SOFT}m bash /job/job.sh; RC=\$?
echo \"rc=\$RC\" > /tmp/out/$RUN/_exit.txt
tar czf /tmp/out.tgz -C /tmp/out $RUN && hf buckets cp /tmp/out.tgz $BUCKET/p4/$RUN/out.tgz || echo 'WARNING: bucket tarball upload failed'
(cd /tmp/out && find $RUN -type f -size -2M -exec cp --parents {} /outputs/p4/ \\; ) 2>/dev/null; cp /tmp/out/$RUN/_exit.txt /outputs/p4/$RUN/ || true; sync
echo HALO_JOB_END run=$RUN rc=\$RC \$(date +%T); exit \$RC"
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
[ "$MODE" = --detach ] && "$HF" buckets create "$NS/halo-runs" --private --exist-ok >/dev/null
OUT=$("$HF" jobs run "$MODE" --name "$NAME" --flavor "$FLAVOR" --timeout "${TIMEOUT_MIN}m" --secrets HF_TOKEN \
  --label "phase=p4" ${LABEL:+--label "$LABEL"} ${HF_EXTRA:-} "${ENV_ARGS[@]}" "${VOLS[@]}" "$IMG" -- bash -lc "$CMD")
echo "$OUT"
if [ "$MODE" = --detach ]; then
  ID=$(grep -oE '[0-9a-f]{24}' <<< "$OUT" | head -1)
  [ -n "$ID" ] || { echo "no job id in the submit output" >&2; exit 1; }
  echo "{\"run\": \"$RUN\", \"job_id\": \"$ID\", \"flavor\": \"$FLAVOR\", \"timeout_min\": $TIMEOUT_MIN, \"submitted\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$LEDGER"
  echo "$ID" > "$SNAP/job_id"
  echo "JOB $RUN $ID https://huggingface.co/jobs/$NS/$ID  outputs: $BUCKET/p4/$RUN"
fi
