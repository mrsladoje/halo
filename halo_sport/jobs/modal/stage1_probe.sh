# Phase 3 Stage 1 on 1x H200 (Modal): Base Gemma 4 on frozen proxy_dice (decision and neutral prompts, 3 seeds),
# then the shared-prefix audit/EV probe (5 conditions, 3 seeds) and the next-token logit identity check on sft-v5b,
# grpo1p2 full-135 and grpo1p2 choice-135. Inputs at /in; results under $HALO_OUT.
set -uo pipefail
cd /workspace
test -f /in/manifest.json || { echo "inputs not mounted at /in" >&2; exit 97; }
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
SERVE='--moe-backend triton --max-model-len 4096'
SEEDS=42+43+44
V5B=mrsladoje/halo-final-gemma4-sft-v5b-bb2bd150@57825d980343134d61cf3995874ba87a24202aaf
FULL=mrsladoje/halo-final-gemma4-grpo1p2-bb2bd150@05190f1c9e0daf005f1bd479efe06c403aefdf4b
CHOICE=mrsladoje/halo-final-gemma4-grpo1p2-choice-bb2bd150@23381b7e8cc760ec9ee17d9e772b4e64512d9de9
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
dl() {  # repo@rev pattern dest
  python -c "from huggingface_hub import snapshot_download as s; import sys; r,v=sys.argv[1].split('@'); print(s(r, revision=v, local_dir=sys.argv[3], allow_patterns=[sys.argv[2]]))" "$1" "$2" "$3"
}
dl $V5B 'sft-adapter/*' $R/v5b && dl $FULL 'checkpoint-135/*' $R/full && dl $CHOICE 'checkpoint-135/*' $R/choice || exit 1
sha256sum $R/v5b/sft-adapter/adapter_model.safetensors $R/full/checkpoint-135/adapter_model.safetensors $R/choice/checkpoint-135/adapter_model.safetensors | tee $O/adapter_sha256.txt
grep -ho '"base_model_name_or_path": *"[^"]*"' $R/full/checkpoint-135/adapter_config.json $R/choice/checkpoint-135/adapter_config.json
python scripts/after_training/merge_peft_adapters.py --adapter_dir $R/v5b/sft-adapter --output_dir $R/sft-merged --device_map auto || exit 1
test -f $R/sft-merged/config.json || { echo 'v5b merge failed' >&2; exit 1; }
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
echo "STAGE1 setup done $(date +%T)"

# Base Gemma 4 on proxy_dice: decision prompt (strict contract) and the neutral p/v/c prompt
( cd /tmp/src && $PYV -m halo_sport.jobs.spike run --inputs /in --model $MODEL --tokenizer $MODEL --serve-args "$SERVE" \
    --plan "e:1:$SEEDS,e_neutral:1:$SEEDS" --out $O/base ); echo "STAGE1_RC base $?"

probe() {  # name merged_dir
  python -m halo_sport.jobs.logit_check hf --model $2 --tokenizer $MODEL --prompts /in/logit_prompts.jsonl --out $O/$1/logits_hf.jsonl; echo "STAGE1_RC $1 logits_hf $?"
  ( cd /tmp/src && $PYV -m halo_sport.jobs.spike run --inputs /in --model $2 --tokenizer $MODEL --serve-args "$SERVE" \
      --plan "shared_prefix:1:$SEEDS" --logit-prompts /in/logit_prompts.jsonl --out $O/$1 ); echo "STAGE1_RC $1 spike $?"
}
mkdir -p $O/v5b $O/full $O/choice
probe v5b $R/sft-merged
for A in full choice; do
  python scripts/after_training/merge_peft_adapters.py --adapter_dir $R/$A/checkpoint-135 --output_dir $R/m-$A --device_map auto; echo "STAGE1_RC $A merge $?"
  test -f $R/m-$A/config.json && probe $A $R/m-$A
  rm -rf $R/m-$A
done
echo "STAGE1 done $(date +%T)"; ls -R $O | head -60
