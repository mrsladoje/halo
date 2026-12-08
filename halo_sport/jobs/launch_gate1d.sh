#!/usr/bin/env bash
# Gate 1d fast model probe on Hugging Face Jobs (PRD §6.4 Stage 0, §8 Gate 1d): a short LoRA SFT on 1,500 corpus
# rows, then 150 probe decisions x G = 16 answers on vLLM, graded with halo_sport/reward.py. Candidates: gemma4 qwen36.
#
#   CORPUS=<dir or rows.jsonl, local or hf://buckets/...> ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh split
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh sft   [gemma4 qwen36]  # 1 epoch LoRA SFT + merge (1x H200 each)
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh probe [gemma4 qwen36]  # after sft ends: vLLM probe (1x H200 each)
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh choose                 # CPU: fetch both summaries, apply the rule
#
# `split` runs on this machine (CPU): halo_sport/jobs/gate1d_split.py refuses any non-calibration match and any corpus
# whose manifest names another engine commit, and writes sft.jsonl, probe.jsonl, split_manifest.json (row hashes)
# and run.json (engine commit, repo commit, corpus path) into $DATA. Every job copies the last two into its outputs.
# DRY RUN BY DEFAULT: `hf jobs run --dry-run` prints the job spec, submits nothing and costs nothing. SUBMIT=1 submits.
# With no candidate, a stage submits both, detached, so they run in parallel. Outputs: $BUCKET/gate1d/<engine 8>/<cand>/.
set -euo pipefail

STAGE=${1:?stage: split, sft, probe or choose}
shift
CANDS=("$@")
[ ${#CANDS[@]} -eq 0 ] && CANDS=(gemma4 qwen36)
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
ENGINE_COMMIT=${ENGINE_COMMIT:?set ENGINE_COMMIT to the engine commit the corpus was generated at}
DATA=${GATE1D_DATA:-$HOME/Projects/white/data/gate1d/${ENGINE_COMMIT:0:8}}
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"

need_split() {
  [ -f "$DATA/split_manifest.json" ] || { echo "no $DATA/split_manifest.json: run the split stage first" >&2; exit 1; }
}

case "$STAGE" in
  split)
    CORPUS=${CORPUS:?set CORPUS to the corpus dir or rows.jsonl (local path or hf://buckets/...)}
    mkdir -p "$DATA/corpus"
    ROWS=$CORPUS
    if [[ "$CORPUS" == hf://* ]]; then
      SRC=${CORPUS%/rows.jsonl}
      "$HF" buckets cp "$SRC/rows.jsonl" "$DATA/corpus/rows.jsonl"
      "$HF" buckets cp "$SRC/manifest.json" "$DATA/corpus/manifest.json"
      ROWS=$DATA/corpus/rows.jsonl
    elif [ -d "$CORPUS" ]; then
      ROWS=$CORPUS/rows.jsonl
    fi
    "$PY" -m halo_sport.jobs.gate1d_split --rows "$ROWS" --engine-commit "$ENGINE_COMMIT" --out "$DATA"
    "$PY" - "$DATA/run.json" "$CORPUS" "$ENGINE_COMMIT" "$(git rev-parse HEAD)" "$(git status --porcelain -- halo_sport | shasum -a 256 | cut -c1-16)" <<'EOF'
import json, sys, time
out, corpus, engine, repo, dirty = sys.argv[1:]
json.dump({"corpus": corpus, "engine_commit": engine, "repo_commit": repo, "halo_sport_dirty_hash": dirty,
           "split_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(out, "w"), indent=1)
EOF
    echo "data -> $DATA"
    ;;
  sft)
    need_split
    for CAND in "${CANDS[@]}"; do
      case "$CAND" in
        gemma4) MODEL=google/gemma-4-26B-A4B-it ;;
        qwen36) MODEL=Qwen/Qwen3.6-35B-A3B ;;
        *) echo "unknown candidate $CAND" >&2; exit 2 ;;
      esac
      OUT=/outputs/gate1d/${ENGINE_COMMIT:0:8}/$CAND
      # Qwen3.6: tilelang for the gated delta rule's backward, then the image's own torch/triton/NVIDIA wheels back
      # (NCCL 2.31.2), exactly as Gate 1c's fix 8533a636.
      PREP=true
      [ "$CAND" = qwen36 ] && PREP="pip list --format=freeze | grep -E '^(torch|triton|nvidia-)' > /tmp/pin.txt && pip install -q tilelang && pip install -q --no-deps -r /tmp/pin.txt && python -c 'import torch; print(\"NCCL\", torch.cuda.nccl.version())'"
      "$HF" jobs run "$MODE" --name "g1d-sft-$CAND" --flavor h200 --timeout 60m --secrets HF_TOKEN \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
        -v ./halo_sport:/workspace/halo_sport:ro -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
        "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
          if [ -e $OUT/sft_start ] && [ '${FORCE:-0}' != 1 ]; then echo '$OUT already holds a run (FORCE=1 replaces it)' >&2; exit 1; fi
          rm -rf $OUT/sft $OUT/sft-merged $OUT/sft_end $OUT/probe
          mkdir -p $OUT && cp /data/split_manifest.json /data/run.json $OUT/
          $PREP
          date +%s > $OUT/sft_start
          halo launch sft halo_sport/jobs/sft_gate1d_$CAND.yaml --output_dir=$OUT/sft
          ADAPTER=\$(ls -d $OUT/sft/checkpoint-* | sort -V | tail -1)
          python scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$ADAPTER\" --output_dir $OUT/sft-merged --device_map auto
          date +%s > $OUT/sft_end"
    done
    ;;
  probe)
    need_split
    for CAND in "${CANDS[@]}"; do
      case "$CAND" in
        gemma4) MODEL=google/gemma-4-26B-A4B-it ;;
        qwen36) MODEL=Qwen/Qwen3.6-35B-A3B ;;
        *) echo "unknown candidate $CAND" >&2; exit 2 ;;
      esac
      OUT=/outputs/gate1d/${ENGINE_COMMIT:0:8}/$CAND
      "$HF" jobs run "$MODE" --name "g1d-probe-$CAND" --flavor h200 --timeout 45m --secrets HF_TOKEN \
        -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" -e PYTHONPATH=/src \
        -v ./halo_sport:/src/halo_sport:ro -v ./jinja-templates:/src/jinja-templates:ro \
        -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
        "$VLLM_IMAGE" -- bash -lc "set -euo pipefail
          test -f $OUT/sft_end || { echo 'no merged SFT model yet: $OUT/sft_end missing' >&2; exit 1; }
          cd /src && python3 -m halo_sport.probe_models run --model $OUT/sft-merged --tokenizer $MODEL \
            --candidate $CAND --questions /data/probe.jsonl --template-root /src \
            --serve-args '--moe-backend triton --max-model-len 4096' --out $OUT/probe
          cp /data/split_manifest.json /data/run.json $OUT/probe/"
    done
    ;;
  choose)
    mkdir -p "$DATA/results"
    for CAND in "${CANDS[@]}"; do
      "$HF" buckets cp "$BUCKET/gate1d/${ENGINE_COMMIT:0:8}/$CAND/probe/summary.json" "$DATA/results/$CAND.summary.json"
    done
    "$PY" -m halo_sport.probe_models choose "$DATA"/results/*.summary.json
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
