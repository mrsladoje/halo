#!/usr/bin/env bash
# Gate 1c smoke jobs on Hugging Face Jobs (PRD §6.4, §8 Gate 1c), one candidate per call.
#
#   halo_sport/jobs/launch_gate1c.sh sft    <gemma4|qwen36|ministral3>  # 10-step LoRA SFT + merge + trainer log-probs (1x H200)
#   halo_sport/jobs/launch_gate1c.sh parity <gemma4|qwen36|ministral3>  # after sft ends: vLLM loads base and merged, gap check (1x H200)
#   halo_sport/jobs/launch_gate1c.sh grpo   <gemma4|qwen36|ministral3>  # vLLM server job + 10-step env GRPO trainer job (2x 1x H200)
#
# DRY RUN BY DEFAULT: `hf jobs run --dry-run` prints the job spec, submits nothing and costs nothing.
# SUBMIT=1 submits paid jobs. Prerequisites (once):
#   uv tool install "huggingface_hub>=1.8.0"    # network groups and -v mounts; hf 0.36.2 has neither
#   hf auth login                               # token with job.write and repo.write; accept the Gemma 4 licence
#   hf buckets create halo-runs --private
#   python -m halo_sport.jobs.make_gate1c_data --rows <generator out>/rows.jsonl --out "$GATE1C_DATA"
# After `grpo`: when the trainer job ends, cancel the server job (`hf jobs cancel <id>`); its --timeout caps the cost.
# Then, on CPU: python -m halo_sport.jobs.check_grades --completions <bucket copy>/grpo-smoke/completions --dataset "$GATE1C_DATA/grpo.jsonl"
set -euo pipefail

STAGE=${1:?stage: sft, parity or grpo}
CAND=${2:?candidate: gemma4, qwen36 or ministral3}
HF=${HF:-hf}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
DATA=${GATE1C_DATA:?set GATE1C_DATA to the dir holding sft.jsonl, grpo.jsonl and parity20.jsonl}
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"

# Server flags every RL rollout server needs (human-docs/huggingface-jobs.md, agent-docs/.../setup.md).
RL_FLAGS=(--port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs --enable-prefix-caching --max-model-len 4096)
case "$CAND" in
  gemma4)
    MODEL=google/gemma-4-26B-A4B-it ATTN=sdpa CHAT=jinja-templates/gemma4/gemma4-reasoning-effort.jinja
    SERVE=(--moe-backend triton --reasoning-parser gemma4 --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja)
    PARITY_SERVE="--moe-backend triton --max-model-len 4096" ;;
  qwen36)
    MODEL=Qwen/Qwen3.6-35B-A3B ATTN=flash_attention_2 CHAT=jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja
    SERVE=(--moe-backend triton --reasoning-parser qwen3 --chat-template /jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja)
    PARITY_SERVE="--moe-backend triton --max-model-len 4096" ;;
  ministral3)
    MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16 ATTN=sdpa CHAT=
    SERVE=(--config-format mistral)
    # The merged export ships config.json alone: serve both on the hf route, inside the 16,384-token scale start.
    PARITY_SERVE="--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 4096" ;;
  *) echo "unknown candidate $CAND" >&2; exit 2 ;;
esac
OUT=/outputs/gate1c/$CAND
# Qwen3.6's gated delta rule: the image's Triton (< 3.7.1) gives wrong chunk_bwd gradients on Hopper, and fla refuses
# to run; tilelang is the kernel backend fla names as the fix.
PREP=true
# tilelang's install re-resolves torch's declared deps and replaces the image's NCCL 2.31.2 with 2.28.9;
# the vLLM weight-sync group then never forms (bootstrap message-size mismatch). Restore the image's
# exact torch/triton/NVIDIA wheels after the install, without deps, and print the NCCL in use.
[ "$CAND" = qwen36 ] && PREP="pip list --format=freeze | grep -E '^(torch|triton|nvidia-)' > /tmp/pin.txt && pip install -q tilelang && pip install -q --no-deps -r /tmp/pin.txt && python -c 'import torch; print(\"NCCL\", torch.cuda.nccl.version())'"
COMMON=(--secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf)

case "$STAGE" in
  sft)
    "$HF" jobs run "$MODE" --name "g1c-sft-$CAND" --flavor h200 --timeout 90m "${COMMON[@]}" \
      -v ./halo_sport:/workspace/halo_sport:ro -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        $PREP
        halo launch sft halo_sport/jobs/sft_smoke_$CAND.yaml
        ADAPTER=\$(ls -d $OUT/sft-smoke/checkpoint-* | sort -V | tail -1)
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$ADAPTER\" --output_dir $OUT/sft-merged --device_map auto
        python halo_sport/jobs/logprob_parity.py trainer --rows /data/parity20.jsonl --base $MODEL \
          --merged $OUT/sft-merged ${CHAT:+--chat-template $CHAT} --attn $ATTN --out $OUT/parity_trainer.json"
    ;;
  parity)
    "$HF" jobs run "$MODE" --name "g1c-parity-$CAND" --flavor h200 --timeout 1h "${COMMON[@]}" \
      -v ./halo_sport:/src/halo_sport:ro -v "$BUCKET:/outputs" \
      "$VLLM_IMAGE" -- python3 /src/halo_sport/jobs/logprob_parity.py engine \
        --trainer-json "$OUT/parity_trainer.json" --serve-args "$PARITY_SERVE" --out "$OUT/parity.json"
    ;;
  grpo)
    GROUP="g1c-grpo-$CAND-$(date +%m%d%H%M%S)"  # unique: a reused group name routes the trainer to an older server
    "$HF" jobs run "$MODE" --name "g1c-vllm-$CAND" --flavor h200 --timeout 90m \
      --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
      -v ./jinja-templates:/jinja-templates:ro \
      "$VLLM_IMAGE" -- vllm serve "$MODEL" "${RL_FLAGS[@]}" "${SERVE[@]}"
    "$HF" jobs run "$MODE" --name "g1c-grpo-$CAND" --flavor h200 --timeout 90m --network-group "$GROUP" \
      "${COMMON[@]}" -e DIST_NCCL_TIMEOUT_MINUTES=60 \
      -v ./halo_sport:/workspace/halo_sport:ro -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "$PREP && "'torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py \
        halo_sport/jobs/grpo_env_smoke_'"$CAND"'.yaml --rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"'
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
