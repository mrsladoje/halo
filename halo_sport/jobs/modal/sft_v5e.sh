# Phase 4 Step 2 SFT on 1x H200 (Modal): sft-v5e, a continuation of the sealed sft-v5d with the v5d recipe. TAG (v5e or
# a second round v5f). Data at /data (sft.jsonl, final_manifest.json, run.json). Merges sft-v5d into the base, trains
# sft_schema_gemma4.yaml's LoRA on it, joins sft-v5d's adapter and the new delta into one exact adapter, pushes the
# delta, the joined adapter and the meta files to a private repo, and seals it (hub_sync: sizes + SHA-256 checked).
set -euo pipefail
cd /workspace
TAG=__TAG__
test -f /data/sft.jsonl && test -f /data/final_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
MODEL=google/gemma-4-26B-A4B-it
CFG=halo_sport/jobs/sft_schema_gemma4.yaml
INIT_REPO=mrsladoje/halo-final-gemma4-sft-v5d-bb2bd150
INIT_REV=3c9be5c12d8fb6667924a066427ce2a14e694c24
REPO=mrsladoje/halo-final-gemma4-sft-$TAG-bb2bd150
R=/tmp/run; O=$HALO_OUT; mkdir -p $R/meta $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HUB_SYNC_SKIP="tokenizer.json,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin,README.md"
cp /data/final_manifest.json /data/run.json $R/meta/
sha256sum /data/sft.jsonl $CFG | tee $R/meta/inputs.sha256 $O/inputs.sha256
python -m halo_sport.jobs.hub_sync preflight --repo $REPO
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$INIT_REPO', '_verified.json', revision='$INIT_REV'))); a=m['adapter']; s('$INIT_REPO', revision='$INIT_REV', local_dir='$R/init-repo', allow_patterns=[a + '/*']); open('$R/init_path','w').write('$R/init-repo/' + a)"
INIT=$(cat $R/init_path); test -f $INIT/adapter_model.safetensors
sha256sum $INIT/adapter_model.safetensors | tee $O/init_adapter.sha256
python scripts/after_training/merge_peft_adapters.py --adapter_dir $INIT --output_dir $R/init-merged --device_map auto
test -f $R/init-merged/config.json
python -c "from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('$R/init-merged'); print('tokenizer', len(t))"
echo "SFT_START $(date +%T)"
set +e
halo launch sft $CFG --output_dir=$R/sft --num_train_epochs=1 --model_name_or_path=$R/init-merged > $O/train.log 2>&1
RC=$?
set -e
grep -E "'loss'|Traceback|Error|train_runtime" $O/train.log | tail -n 60 || true
[ $RC = 0 ] || { echo "SFT failed (exit $RC)" >&2; tail -50 $O/train.log; exit 1; }
echo "SFT_END $(date +%T)"
ADAPTER=$(ls -d $R/sft/checkpoint-* | sort -V | tail -1)
cp $ADAPTER/trainer_state.json $O/trainer_state.json
python -m halo_sport.jobs.hub_sync summary --trainer-state $ADAPTER/trainer_state.json | tee $O/summary.txt
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $ADAPTER --path-in-repo delta-adapter
python -m halo_sport.join_adapters --first $INIT --second $ADAPTER --out $R/joined | tee $O/join.txt
rm -rf $R/init-merged
python - <<PY | tee $O/adapter_info.json
import json, hashlib
from safetensors.torch import load_file
sd = load_file("$R/joined/adapter_model.safetensors")
cfg = json.load(open("$R/joined/adapter_config.json"))
mods = {k.rsplit(".lora_", 1)[0] for k in sd}
print(json.dumps({"r": cfg["r"], "alpha": cfg["lora_alpha"], "modules": len(mods), "dtype": str(next(iter(sd.values())).dtype),
                  "sha256": hashlib.sha256(open("$R/joined/adapter_model.safetensors", "rb").read()).hexdigest()}))
PY
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/joined --path-in-repo sft-adapter
python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/meta --path-in-repo meta
python -m halo_sport.jobs.hub_sync seal --repo $REPO --meta stage=sft --meta candidate=gemma4 --meta tag=$TAG \
  --meta engine_commit=bb2bd150 --meta base=$MODEL --meta adapter=sft-adapter --meta merged=none \
  --meta init=$INIT_REPO@$INIT_REV --meta config=$CFG --out $R/verified.json
cp $R/verified.json $O/sft_verified.json
echo "SFT_JOB_DONE $TAG"
