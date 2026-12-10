#!/usr/bin/env bash
# Phase 4 GRPO on HF Jobs: one vLLM server job (vllm-0.32.0-1.3.0 image, Halo's patched server, the Phase 2 serve flags)
# and one trainer job (hopper-1.3.0, hf/grpo_trainer.sh) in a fresh network group; the trainer cancels the server when
# it ends. Adapters only go to REPO (hub_sync push + seal); no merged weights anywhere.
#   NAME=p4-pilot-full777 CFG=halo_sport/jobs/grpo_v3_gemma4.yaml ARM=full WEIGHTS="{choice: .., p: .., ...}" SEED=777 \
#   STEPS=90 STOP=90 SAVE=30 SFT_REPO=... SFT_REV=<40> REPO=mrsladoje/<new repo> DATA=<dir with grpo.jsonl> \
#   TIMEOUT_MIN=120 [SUBMIT=1] halo_sport/jobs/hf/launch_grpo.sh
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
: "${NAME:?}" "${CFG:?}" "${ARM:?}" "${SEED:?}" "${STEPS:?}" "${STOP:?}" "${SAVE:?}" "${SFT_REPO:?}" "${SFT_REV:?}" "${REPO:?}" "${DATA:?}" "${TIMEOUT_MIN:?}"
WEIGHTS=${WEIGHTS:-}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
ROOT=${HF_P4_ROOT:-/Users/admin/Projects/white/data/phase4/hf}
[ -z "$(git status --porcelain -- halo_sport)" ] || { echo "commit halo_sport first" >&2; exit 2; }
[ -f "$DATA/grpo.jsonl" ] || { echo "no $DATA/grpo.jsonl" >&2; exit 2; }
[ ${#SFT_REV} = 40 ] || { echo "SFT_REV must be a full revision" >&2; exit 2; }
MODEL=google/gemma-4-26B-A4B-it
GROUP="p4g-$NAME-$(date +%m%d%H%M%S)"
SERVER_TIMEOUT=$(( TIMEOUT_MIN + 10 ))
MODE=--dry-run; [ "${SUBMIT:-0}" = 1 ] && MODE=--detach
SNAP=$ROOT/_launch/$GROUP; mkdir -p "$SNAP"; rsync -a ./jinja-templates/ "$SNAP/jinja-templates/"
OUT=$("$HF" jobs run "$MODE" --name "$NAME-vllm" --flavor h200 --timeout "${SERVER_TIMEOUT}m" --label phase=p4 \
  --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 -e HF_HOME=/tmp/hf --secrets HF_TOKEN \
  -v "$SNAP/jinja-templates:/jinja-templates:ro" \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- vllm serve "$MODEL" --port 8000 --dtype auto \
  --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --max-model-len 4096 --moe-backend triton --reasoning-parser gemma4 \
  --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja)
echo "$OUT" | tail -3
SID=none
if [ "$MODE" = --detach ]; then
  SID=$(grep -oE '[0-9a-f]{24}' <<< "$OUT" | head -1); [ -n "$SID" ] || { echo "no server job id" >&2; exit 1; }
  echo "{\"run\": \"$NAME-vllm\", \"job_id\": \"$SID\", \"flavor\": \"h200\", \"timeout_min\": $SERVER_TIMEOUT, \"submitted\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> "$ROOT/ledger.jsonl"
  echo "SERVER $SID"
fi
JOB=$SNAP/trainer.sh
sed -e "s|__CFG__|$CFG|" -e "s|__ARM__|$ARM|" -e "s|__WEIGHTS__|$WEIGHTS|" -e "s|__SEED__|$SEED|" -e "s|__STEPS__|$STEPS|" \
  -e "s|__STOP__|$STOP|" -e "s|__SAVE__|$SAVE|" -e "s|__SFT_REPO__|$SFT_REPO|" -e "s|__SFT_REV__|$SFT_REV|" \
  -e "s|__REPO__|$REPO|" -e "s|__SERVER_JOB__|$SID|" halo_sport/jobs/hf/grpo_trainer.sh > "$JOB"
echo "REPO_COMMIT=$(git rev-parse HEAD) NAME=$NAME ARM=$ARM WEIGHTS=$WEIGHTS SEED=$SEED STEPS=$STEPS STOP=$STOP SAVE=$SAVE SFT=$SFT_REPO@$SFT_REV REPO=$REPO DATA=$DATA SERVER=$SID GROUP=$GROUP" | tee "$SNAP/launch.txt"
NAME=$NAME TIMEOUT_MIN=$TIMEOUT_MIN FLAVOR=h200 IMAGE=train MOUNTS="$DATA:/data" \
  ENVS="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" HF_EXTRA="--network-group $GROUP" \
  halo_sport/jobs/hf/hf_run.sh "$JOB"
