#!/usr/bin/env bash
# GRPO phase 1 phase-time smoke (lead plan Dec 9, step 1) on Hugging Face Jobs. Pushes nothing to any model repo.
#
#   launch_grpo_smoke.sh check            # CPU job, halo image: parse the A and B configs, pre-load checks, render parity
#   launch_grpo_smoke.sh run <A|B|C>      # 1x H200 vLLM server + 1x H200 trainer on the sealed SFT v5 model
#
# Run settings live in halo_sport/jobs/grpo_smoke.py (RUNS). C: EXTRA_C='{"num_generations": ..., ...}' names the
# chosen geometry plus rollout_actor_budget / max_concurrent_rollouts 32 (only after A's phase times).
# The trainer waits for the server's /health, then trains under `timeout` (wall_min of the run + 3 min for the model
# load and the first weight push) and up to max_steps. It prints its output dir (no weights) as gzip+base64 between
# SMOKE_OUT_B64_BEGIN/END, copies it to the bucket, then cancels its server.
# DRY RUN BY DEFAULT; SUBMIT=1 submits.
set -euo pipefail

STAGE=${1:?stage: check or run}
RUN=${2:-}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
HUBPY=${HUBPY:-$(dirname "$HF")/python}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
DATA=${DATA:-/Users/admin/Projects/white/data/final/bb2bd150-s138-gemma4-v5}
SFT_REPO=$NS/halo-sport-gemma4-stage1-format-sft
SFT_REV_EXPECTED=b3f0f31f
MODEL=google/gemma-4-26B-A4B-it
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
PRICE_H200=5.00
SERVE=(--moe-backend triton --reasoning-parser gemma4 --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja)
RL_FLAGS=(--port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs --enable-prefix-caching --max-model-len 4096)
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"
CODE=.
calc() { "$PY" -c "print(round($1, 2))"; }

snapshot() {
  local dir=$DATA/_launch/$1
  mkdir -p "$dir/code"
  rsync -a --delete ./halo_sport/ "$dir/code/halo_sport/"
  rsync -a --delete ./jinja-templates/ "$dir/code/jinja-templates/"
  printf '%s\n' "REPO_COMMIT=$(git rev-parse HEAD)" "RUN=$RUN" "EXTRA_C=${EXTRA_C:-}" \
    "SUBMITTED_AT=$(date -u +%Y-%m-%dT%H:%M:%S)" > "$dir/run.env"
  CODE=$dir/code
}

JOB_ID=
run_job() {
  local name=$1 out
  shift
  out=$("$HF" jobs run "$MODE" --name "$name" "$@")
  echo "$out"
  JOB_ID=
  if [ "$MODE" = --detach ]; then
    JOB_ID=$(grep -oE '[0-9a-f]{24}' <<< "$out" | head -1)
    [ -n "$JOB_ID" ] || { echo "no job id in the submit output of $name" >&2; exit 1; }
    echo "JOB $name $JOB_ID https://huggingface.co/jobs/$NS/$JOB_ID"
  fi
}

case "$STAGE" in
  check)
    [ "$MODE" = --detach ] && snapshot smoke-check
    run_job "smoke-check" --flavor cpu-upgrade --timeout 25m --secrets HF_TOKEN -e HF_HOME=/tmp/hf \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$CODE/jinja-templates:/workspace/jinja-templates:ro" \
      -v "$DATA:/data:ro" "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail; cd /workspace
        python -m halo_sport.jobs.grpo_smoke check --runs ${RUNS:-A,B} ${EXTRA:+--extra '$EXTRA'} --rows /data/grpo.jsonl"
    ;;

  run)
    case "$RUN" in A|B) EXTRA_JSON= ;; C) EXTRA_JSON=${EXTRA_C:?set EXTRA_C to the run C keys (JSON)} ;;
      *) echo "run A, B or C" >&2; exit 2 ;; esac
    WALL=$(python3 -m halo_sport.jobs.grpo_smoke wall --run "$RUN" ${EXTRA_JSON:+--extra "$EXTRA_JSON"})
    # The sealed revision: the commit that wrote _verified.json; refuse anything but SFT v5's seal.
    SFT_REV=$("$HUBPY" -c "
from huggingface_hub import HfApi
api = HfApi()
sealed = [c for c in api.list_repo_commits('$SFT_REPO') if c.title.startswith('verified:')]
assert sealed and api.file_exists('$SFT_REPO', '_verified.json', revision=sealed[0].commit_id)
print(sealed[0].commit_id)")
    [ "${SFT_REV:0:8}" = "$SFT_REV_EXPECTED" ] || { echo "sealed revision $SFT_REV is not $SFT_REV_EXPECTED" >&2; exit 1; }
    TRAIN_WALL=$(( WALL + 3 ))
    TRAINER_TIMEOUT=$(( TRAIN_WALL + 12 ))  # + SFT download and merge (~3 min), server wait (~4 min measured), end
    SERVER_TIMEOUT=$(( TRAINER_TIMEOUT + 1 ))
    echo "estimate smoke $RUN: ~8 min setup + ${TRAIN_WALL} min training wall + ~2 min end, 2x H200 ~" \
      "\$$(calc "2 * (8 + $TRAIN_WALL + 2) / 60 * $PRICE_H200"); timeouts ${TRAINER_TIMEOUT}m + ${SERVER_TIMEOUT}m cap it at" \
      "\$$(calc "($TRAINER_TIMEOUT + $SERVER_TIMEOUT) / 60 * $PRICE_H200"). SFT $SFT_REPO@$SFT_REV. No hub push."
    [ "$MODE" = --detach ] && snapshot "smoke-$RUN"
    GROUP="smoke-grpo-$(tr A-Z a-z <<< "$RUN")-$(date +%m%d%H%M%S)"
    run_job "smoke-vllm-$RUN" --flavor h200 --timeout "${SERVER_TIMEOUT}m" --label "smoke=$RUN" \
      --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 -e HF_HOME=/tmp/hf --secrets HF_TOKEN \
      -v "$CODE/jinja-templates:/jinja-templates:ro" \
      "$VLLM_IMAGE" -- vllm serve "$MODEL" "${RL_FLAGS[@]}" "${SERVE[@]}"
    SERVER_ID=${JOB_ID:-SERVER}
    OUT=/outputs/smoke/$RUN
    run_job "smoke-grpo-$RUN" --flavor h200 --timeout "${TRAINER_TIMEOUT}m" --label "smoke=$RUN" --network-group "$GROUP" \
      --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf \
      -e DIST_NCCL_TIMEOUT_MINUTES=60 \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$CODE/jinja-templates:/workspace/jinja-templates:ro" \
      -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /data/grpo.jsonl || { echo 'data not mounted at /data' >&2; exit 97; }
        sha256sum /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja  # the file the server serves
        R=/tmp/run; mkdir -p \$R $OUT; sha256sum /data/grpo.jsonl
        python -m halo_sport.jobs.grpo_smoke config --run $RUN ${EXTRA_JSON:+--extra '$EXTRA_JSON'} --out \$R/cfg.yaml
        python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); print('SEALED', json.dumps(m)[:300]); a=m['adapter']; print(s('$SFT_REPO', revision='$SFT_REV', local_dir='/tmp/run/sft-repo', allow_patterns=[a + '/*'])); open('/tmp/run/adapter_path','w').write('/tmp/run/sft-repo/' + a)\"
        ADAPTER=\$(cat \$R/adapter_path); test -f \$ADAPTER/adapter_model.safetensors || { echo 'sealed SFT adapter not downloaded' >&2; exit 1; }
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$ADAPTER --output_dir \$R/sft-merged --device_map auto
        test -f \$R/sft-merged/config.json || { echo 'merge of base + SFT adapter failed' >&2; exit 1; }
        # The adapter dir carries no tokenizer.json (hub_sync skips it), so the merge saved a 5-token tokenizer:
        # write the base tokenizer over it, as the server's (the engine preflight compares their renders).
        python -c \"from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('\$R/sft-merged'); print('tokenizer', len(t))\"
        URL=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000
        for i in \$(seq 60); do curl -sf \$URL/health >/dev/null && break; sleep 10; done
        curl -sf \$URL/health >/dev/null || { echo 'server not healthy after 10 min' >&2; hf jobs cancel $SERVER_ID || true; exit 1; }
        echo SMOKE_TRAIN_START \$(date +%s)
        RC=0
        timeout -s INT -k 60 ${TRAIN_WALL}m torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py \$R/cfg.yaml \
          --model_name_or_path=\$R/sft-merged --model_name=$MODEL --output_dir=\$R/grpo --rollout_server_url=\$URL || RC=\$?
        echo SMOKE_TRAIN_END \$(date +%s) exit \$RC
        hf jobs cancel $SERVER_ID || echo 'cancel the server by hand: $SERVER_ID'
        ls -la \$R/grpo || true
        tar czf \$R/smoke_out.tgz -C \$R --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin' grpo cfg.yaml || true
        echo SMOKE_OUT_B64_BEGIN; base64 -w 0 \$R/smoke_out.tgz; echo; echo SMOKE_OUT_B64_END
        cp \$R/smoke_out.tgz $OUT/ || true
        hf buckets cp \$R/smoke_out.tgz $BUCKET/smoke/$RUN/smoke_out.tgz || true
        sync; [ \$RC = 0 ] || [ \$RC = 124 ] || [ \$RC = 130 ] || exit \$RC"
    if [ "$MODE" = --detach ]; then
      echo "server $SERVER_ID trainer $JOB_ID group $GROUP: cancel the server when the trainer ends: $HF jobs cancel $SERVER_ID"
    fi
    ;;
  *) echo "unknown stage $STAGE (check, run)" >&2; exit 2 ;;
esac
