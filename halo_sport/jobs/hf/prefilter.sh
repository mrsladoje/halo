# Phase 4 Step 2 pool prefilter on 1x H200 (HF Jobs): the promoted RL parent answers every pool v4 candidate 8 times
# at the GRPO rollout sampling (T 0.8, top-p 0.95, 360 tokens, seed 42, GRPO system prompt, thinking off), on stock
# vLLM 0.32.0 (vllm_env.sh). Inputs at /ev = data/pool_v4/prefilter (manifest.json + prefilter.jsonl, 3,070 items).
# Placeholders: __SFT_REPO__ / __SFT_REV__ (sealed parent, full revision).
set -uo pipefail
cd /workspace
test -f /ev/manifest.json && test -f /ev/prefilter.jsonl || { echo 'prefilter inputs not mounted at /ev' >&2; exit 97; }
SFT_REPO=__SFT_REPO__; SFT_REV=__SFT_REV__
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
SERVE='--moe-backend triton --max-model-len 4096'
sha256sum /ev/prefilter.jsonl | tee $O/inputs.sha256
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)" || exit 1
AD=$(cat $R/adapter_path); sha256sum $AD/adapter_model.safetensors | tee $O/parent_adapter.sha256
python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir $R/merged --device_map auto || exit 1
test -f $R/merged/config.json || { echo 'merge failed' >&2; exit 1; }
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
echo "PREFILTER setup done $(date +%T) parent $SFT_REPO@$SFT_REV"
cd /tmp/src
$PYV -m halo_sport.jobs.spike run --inputs /ev --model $R/merged --tokenizer $MODEL --serve-args "$SERVE" \
  --plan "prefilter:8:42:0.8" --out $O/pf
RC=$?
echo "PREFILTER_RC $RC $(date +%T)"; ls -la $O/pf
test -s $O/pf/prefilter.seed42.jsonl || exit 1
wc -l $O/pf/prefilter.seed42.jsonl
