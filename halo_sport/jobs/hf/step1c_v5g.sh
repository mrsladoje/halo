# Phase 4 sft-v5g on ONE warm HF Jobs H200 (user request Dec 10): one SFT hop from sealed sft-v5@b3f0f31f
# (r32 parent + new r32 = r64 joined), 2 epochs, a checkpoint at each epoch end (mid = epoch 1, final = epoch 2), both
# joined with the parent and pushed as adapters only (sft-adapter = final, mid-adapter = epoch 1), sealed with hub_sync.
# Then, in the same job: full development evaluation of final and mid (Gate 2 gate2-v4, spike suite with proxy_dice,
# s2 = pairs5d + copy5d + shared_prefix, copy5e, copy_fresh, copy_fresh2), and copy_fresh2 on sealed sft-v5d and v5f.
# Inputs: /data = data/final/bb2bd150-s138-gemma4-v5g, /ev = data/phase4/ev_p4g (gate2 spike s2 c5e cf cf2).
set -uo pipefail
cd /workspace
TAG=v5g
MODEL=google/gemma-4-26B-A4B-it
CFG=halo_sport/jobs/sft_schema_gemma4.yaml
INIT_REPO=mrsladoje/halo-sport-gemma4-stage1-format-sft
INIT_REV=b3f0f31f98daf68183e74bf91b6745beda027f2e
REPO=mrsladoje/halo-final-gemma4-sft-$TAG-bb2bd150
V5D=mrsladoje/halo-final-gemma4-sft-v5d-bb2bd150@3c9be5c12d8fb6667924a066427ce2a14e694c24
V5F=mrsladoje/halo-final-gemma4-sft-v5f-bb2bd150@SEALED
R=/tmp/run; O=$HALO_OUT; mkdir -p $R/meta $O/sft
SERVE='--moe-backend triton --max-model-len 4096'
SEEDS=42+43+44
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HUB_SYNC_SKIP="tokenizer.json,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin,README.md"
test -f /data/sft.jsonl && test -f /ev/cf2/manifest.json && test -f /ev/gate2/dev_rows.jsonl || { echo 'inputs not mounted' >&2; exit 97; }
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
# ---------------------------------------------------------------- SFT
echo "V5G_SFT_START $(date +%T)"
cp /data/final_manifest.json /data/run.json $R/meta/
sha256sum /data/sft.jsonl $CFG | tee $R/meta/inputs.sha256 $O/sft/inputs.sha256
python -m halo_sport.jobs.hub_sync preflight --repo $REPO || exit 1
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$INIT_REPO', '_verified.json', revision='$INIT_REV'))); a=m['adapter']; s('$INIT_REPO', revision='$INIT_REV', local_dir='$R/init-repo', allow_patterns=[a + '/*']); open('$R/init_path','w').write('$R/init-repo/' + a)" || exit 1
INIT=$(cat $R/init_path); test -f $INIT/adapter_model.safetensors || exit 1
sha256sum $INIT/adapter_model.safetensors | tee $O/sft/init_adapter.sha256
python scripts/after_training/merge_peft_adapters.py --adapter_dir $INIT --output_dir $R/init-merged --device_map auto || exit 1
python -c "from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('$R/init-merged'); print('tokenizer', len(t))"
halo launch sft $CFG --output_dir=$R/sft --num_train_epochs=2 --save_strategy=epoch --model_name_or_path=$R/init-merged > $O/sft/train.log 2>&1
RC=$?
grep -E "'loss'|Traceback|Error|train_runtime" $O/sft/train.log | tail -n 30 || true
[ $RC = 0 ] || { echo "V5G_SFT_RC $RC"; tail -50 $O/sft/train.log; exit 1; }
echo "V5G_SFT_END $(date +%T)"
rm -rf $R/init-merged
CKS=($(ls -d $R/sft/checkpoint-* | sort -V)); echo "CHECKPOINTS ${CKS[*]}"
[ ${#CKS[@]} -ge 2 ] || { echo "V5G expected 2 epoch checkpoints"; exit 1; }
MID=${CKS[0]}; FIN=${CKS[-1]}
cp $FIN/trainer_state.json $O/sft/trainer_state.json
python -m halo_sport.jobs.hub_sync summary --trainer-state $FIN/trainer_state.json | tee $O/sft/summary.txt
python -m halo_sport.join_adapters --first $INIT --second $FIN --out $R/joined | tee $O/sft/join_final.txt
python -m halo_sport.join_adapters --first $INIT --second $MID --out $R/joined_mid | tee $O/sft/join_mid.txt
for D in joined joined_mid; do sha256sum $R/$D/adapter_model.safetensors | tee $O/sft/$D.sha256; done
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $FIN --path-in-repo delta-adapter || exit 1
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $MID --path-in-repo mid-delta-adapter || exit 1
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/joined --path-in-repo sft-adapter || exit 1
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/joined_mid --path-in-repo mid-adapter || exit 1
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/meta --path-in-repo meta || exit 1
python -m halo_sport.jobs.hub_sync seal --repo $REPO --meta stage=sft --meta candidate=gemma4 --meta tag=$TAG \
  --meta engine_commit=bb2bd150 --meta base=$MODEL --meta adapter=sft-adapter --meta mid_adapter=mid-adapter \
  --meta mid_step=$(basename $MID) --meta final_step=$(basename $FIN) --meta merged=none \
  --meta init=$INIT_REPO@$INIT_REV --meta config=$CFG --meta epochs=2 --out $R/verified.json || exit 1
cp $R/verified.json $O/sft/sft_verified.json
REV=$(python -c "
from huggingface_hub import HfApi
s = [c for c in HfApi().list_repo_commits('$REPO') if c.title.startswith('verified:')]
print(s[0].commit_id)")
echo "V5G_SEALED $REPO@$REV $(date +%T)"
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
# ---------------------------------------------------------------- evaluation
evalall () {  # $1 label, $2 merged dir
  local A=$1 M=$2
  ( cd /tmp/src
    $PYV -m halo_sport.jobs.spike run --inputs /ev/cf2 --model $M --tokenizer $MODEL --serve-args "$SERVE" --plan "copy5d:1:$SEEDS" --out $O/$A/cf2; echo "V5G_RC $A cf2 $?"
    $PYV -m halo_sport.jobs.spike run --inputs /ev/cf --model $M --tokenizer $MODEL --serve-args "$SERVE" --plan "copy5d:1:$SEEDS" --out $O/$A/cf; echo "V5G_RC $A cf $?"
    $PYV -m halo_sport.jobs.spike run --inputs /ev/c5e --model $M --tokenizer $MODEL --serve-args "$SERVE" --plan "copy5d:1:$SEEDS" --out $O/$A/c5e; echo "V5G_RC $A c5e $?"
    $PYV -m halo_sport.jobs.spike run --inputs /ev/s2 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
      --plan "pairs5d:1:$SEEDS,copy5d:1:$SEEDS,shared_prefix:1:$SEEDS" --out $O/$A/s2; echo "V5G_RC $A s2 $?"
    $PYV -m halo_sport.jobs.gate2 run --inputs /ev/gate2 --base $MODEL --tokenizer $MODEL --sft $M --sft-repo $REPO \
      --sft-revision $REV --serve-args "$SERVE" --out $O/$A/g2 --base-raw /ev/gate2/base_raw; echo "V5G_RC $A gate2 $?"
    $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $M --tokenizer $MODEL --out $O/$A/sp; echo "V5G_RC $A spike $?"
  )
}
for X in final:joined mid:joined_mid; do
  A=${X%%:*}; D=${X#*:}; mkdir -p $O/$A
  echo "V5G_EVAL_START $A $(date +%T)"
  sha256sum $R/$D/adapter_model.safetensors | tee $O/$A/adapter_sha256.txt
  python scripts/after_training/merge_peft_adapters.py --adapter_dir $R/$D --output_dir $R/m-$A --device_map auto; echo "V5G_RC $A merge $?"
  test -f $R/m-$A/config.json && evalall $A $R/m-$A
  rm -rf $R/m-$A
  echo "V5G_EVAL_END $A $(date +%T)"
done
# copy_fresh2 on the comparison points
for X in v5d:$V5D v5f:$V5F; do
  A=${X%%:*}; RR=${X#*:}; RP=${RR%@*}; RV=${RR#*@}
  if [ "$RV" = SEALED ]; then RV=$(python -c "
from huggingface_hub import HfApi
s = [c for c in HfApi().list_repo_commits('$RP') if c.title.startswith('verified:')]
print(s[0].commit_id)"); fi
  mkdir -p $O/$A; echo "V5G_EVAL_START $A $RP@$RV $(date +%T)"
  python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$RP', '_verified.json', revision='$RV'))); a=m['adapter']; s('$RP', revision='$RV', local_dir='$R/alt-$A', allow_patterns=[a + '/*']); open('$R/alt-$A.path','w').write('$R/alt-$A/' + a)" || { echo "V5G_RC $A download 1"; continue; }
  sha256sum $(cat $R/alt-$A.path)/adapter_model.safetensors | tee $O/$A/adapter_sha256.txt
  python scripts/after_training/merge_peft_adapters.py --adapter_dir $(cat $R/alt-$A.path) --output_dir $R/m-$A --device_map auto; echo "V5G_RC $A merge $?"
  ( cd /tmp/src; $PYV -m halo_sport.jobs.spike run --inputs /ev/cf2 --model $R/m-$A --tokenizer $MODEL --serve-args "$SERVE" --plan "copy5d:1:$SEEDS" --out $O/$A/cf2; echo "V5G_RC $A cf2 $?" )
  rm -rf $R/m-$A $R/alt-$A
done
echo "V5G_DONE $(date +%T)"; ls -R $O | head -80
