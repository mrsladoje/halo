# Transfer ladder blind gate (design: halo_sport/docs/phase4/eval_ladder_design.md §6) on 1x H200, IMAGE=train.
# Development splits only, mounted at /ev (ladder_gate inputs: r1, r2, prefix, ladder, r3_questions, fewshot, gate30).
# 1. base google/gemma-4-26B-A4B-it: R3 stage 1 (greedy), then factored x 3 seeds, few-shot and reasoning x 1 seed on
#    R3 stage 2 (shared candidates = base stage-1 letters), R1, R2 (M10a generator, new seed) and the bet ladder; the
#    shared-prefix probe with the Halo prompt x 3 seeds. Every completion records its tokens, every set its wall time.
# 2. sft-v5g (sealed adapter, merged on the base): the same development sets in decision mode x 3 seeds. Before the
#    freeze only parse coverage and answer length on 30 items per rung are read (ladder_gate score); the rest stays
#    unread until the freeze commit.
# No sealed file is mounted. Placeholders: __SFT_REPO__ / __SFT_REV__.
set -uo pipefail
cd /workspace
SFT_REPO=__SFT_REPO__; SFT_REV=__SFT_REV__
test -f /ev/manifest.json && test -f /ev/fewshot.json && test -f /ev/r3_questions.jsonl || { echo 'gate inputs not mounted at /ev' >&2; exit 97; }
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)" || exit 1
sha256sum $(cat $R/adapter_path)/adapter_model.safetensors | tee $O/sft_adapter_sha256.txt
python scripts/after_training/merge_peft_adapters.py --adapter_dir $(cat $R/adapter_path) --output_dir $R/sft-merged --device_map auto || exit 1
test -f $R/sft-merged/config.json || { echo 'SFT merge failed' >&2; exit 1; }
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
echo "GATE setup done $(date +%T)"
cd /tmp/src
$PYV -m halo_sport.jobs.ladder_gate run --inputs /ev --model $MODEL --tokenizer $MODEL --name base --out $O/raw
echo "GATE_RC base $? $(date +%T)"
$PYV -m halo_sport.jobs.ladder_gate run --inputs /ev --model $R/sft-merged --tokenizer $MODEL --name sft \
  --candidates $O/raw/base --out $O/raw
echo "GATE_RC sft $? $(date +%T)"
pkill -f "vllm serve" || true
echo "GATE done $(date +%T)"; ls -la $O/raw/base $O/raw/sft | head -80
