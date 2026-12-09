# Phase 4 Step 2 evaluation of one sealed SFT model (stage2_eval.sh plus the copy5e second reserved column set at
# /ev/c5e; TAG=v5d runs copy5e only, as the comparison point for the v5e parent decision). Phase 3 Stage 2 evaluation of one sealed SFT model on 1x H200 (Modal). TAG (substituted before launch): v5d,
# v5d-ctrl or v5b. Inputs at /ev: gate2/ (gate2-v4 + base_raw/, base answers reused), spike/ (football dev suite,
# frozen proxy_dice "e") and s2/ (the Stage 2 paired intervention suite, unhinted stake-copy set, shared-prefix
# probe). v5d and v5d-ctrl run all three; v5b (sealed before, its Gate 2 and spike suite ran in phase 1) runs s2 only.
set -uo pipefail
cd /workspace
TAG=__TAG__
test -f /ev/gate2/dev_rows.jsonl && test -f /ev/s2/manifest.json && test -f /ev/c5e/manifest.json || { echo 'eval inputs not mounted at /ev' >&2; exit 97; }
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
SERVE='--moe-backend triton --max-model-len 4096'
SEEDS=42+43+44
REPO=mrsladoje/halo-final-gemma4-sft-$TAG-bb2bd150
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
if [ "$TAG" = v5b ]; then REV=57825d980343134d61cf3995874ba87a24202aaf; else
  REV=$(python -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
s = [c for c in api.list_repo_commits('$REPO') if c.title.startswith('verified:')]
if not s or not api.file_exists('$REPO', '_verified.json', revision=s[0].commit_id):
    sys.exit(3)
print(s[0].commit_id)") || { echo "$REPO not sealed" >&2; exit 1; }
fi
echo "STAGE2_MODEL $REPO@$REV"
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$REPO', '_verified.json', revision='$REV'))); a=m['adapter']; s('$REPO', revision='$REV', local_dir='$R/repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/repo/' + a)" || exit 1
AD=$(cat $R/adapter_path)
sha256sum $AD/adapter_model.safetensors | tee $O/adapter_sha256.txt
python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir $R/merged --device_map auto || exit 1
test -f $R/merged/config.json || { echo 'merge failed' >&2; exit 1; }
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
echo "STAGE2 setup done $(date +%T)"
cd /tmp/src
( $PYV -m halo_sport.jobs.spike run --inputs /ev/c5e --model $R/merged --tokenizer $MODEL --serve-args "$SERVE" \
    --plan "copy5d:1:$SEEDS" --out $O/c5e ); echo "STAGE2_RC c5e $?"
if [ "$TAG" = v5d ]; then echo "STAGE2 done (copy5e only) $(date +%T)"; ls -R $O | head -40; exit 0; fi
( $PYV -m halo_sport.jobs.spike run --inputs /ev/s2 --model $R/merged --tokenizer $MODEL --serve-args "$SERVE" \
    --plan "pairs5d:1:$SEEDS,copy5d:1:$SEEDS,shared_prefix:1:$SEEDS" --out $O/s2 ); echo "STAGE2_RC s2 $?"
if [ "$TAG" != v5b ]; then
  $PYV -m halo_sport.jobs.gate2 run --inputs /ev/gate2 --base $MODEL --tokenizer $MODEL --sft $R/merged --sft-repo $REPO \
    --sft-revision $REV --serve-args "$SERVE" --out $O/g2 --base-raw /ev/gate2/base_raw; echo "STAGE2_RC gate2 $?"
  $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $R/merged --tokenizer $MODEL --out $O/sp; echo "STAGE2_RC spike $?"
fi
echo "STAGE2 done $(date +%T)"; ls -R $O | head -60
