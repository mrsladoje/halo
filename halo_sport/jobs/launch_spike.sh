#!/usr/bin/env bash
# GRPO phase 1 diagnostic spike (lead plan Dec 9, step 2): ONE 1x H200 job built on launch_final.sh's gate2 stage.
# It merges the sealed SFT v5 adapter on the container disk, serves the merged model on stock vLLM 0.32.0 (own venv),
# samples every spike set (halo_sport/jobs/spike.py run) and prints the raw answers as tar+gzip+base64 between
# SPIKE_RAW_B64_BEGIN/END, then copies them to the bucket. No weights are pushed anywhere.
#
#   SPIKE_IN=<dir from spike.py inputs> [SUBMIT=1] launch_spike.sh
set -euo pipefail

HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
HUBPY=${HUBPY:-$(dirname "$HF")/python}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
SPIKE_IN=${SPIKE_IN:?set SPIKE_IN to the spike.py inputs dir}
# SPIKE_SFT_REPO / SPIKE_SFT_REV: another sealed SFT model (default SFT v5).
SFT_REPO=${SPIKE_SFT_REPO:-$NS/halo-sport-gemma4-stage1-format-sft}
SFT_REV_EXPECTED=${SPIKE_SFT_REV:-b3f0f31f}
MODEL=google/gemma-4-26B-A4B-it
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
PRICE_H200=5.00
TIMEOUT=${SPIKE_TIMEOUT:-35m}
TAG=${SPIKE_TAG:-spike}            # names the bucket file and the local launch snapshot
RUN_ARGS=${SPIKE_RUN_ARGS:-}       # e.g. --edits-only
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"
CODE=.
[ -f "$SPIKE_IN/manifest.json" ] || { echo "no $SPIKE_IN/manifest.json: run spike.py inputs first" >&2; exit 1; }
"$PY" -c "
import json
from halo_sport.evaluate import refuse_held_out
import os
rows = [json.loads(x) for f in json.load(open('$SPIKE_IN/manifest.json'))['sets'] for x in open('$SPIKE_IN/' + f + '.jsonl') if os.path.exists('$SPIKE_IN/' + f + '.jsonl')]
refuse_held_out(rows, allow=())  # every set: no held-out match (pool sets hold calibration matches)
refuse_held_out([r for r in rows if not r['id'].startswith(('tags:', 'plain:')) and r.get('match')])  # dev rows: development matches only
print('spike inputs:', json.load(open('$SPIKE_IN/manifest.json'))['sets'], len(rows), 'development rows checked')"
SFT_REV=$("$HUBPY" -c "
from huggingface_hub import HfApi
api = HfApi()
sealed = [c for c in api.list_repo_commits('$SFT_REPO') if c.title.startswith('verified:')]
assert sealed and api.file_exists('$SFT_REPO', '_verified.json', revision=sealed[0].commit_id)
print(sealed[0].commit_id)")
[ "${SFT_REV:0:8}" = "$SFT_REV_EXPECTED" ] || { echo "sealed revision $SFT_REV is not $SFT_REV_EXPECTED" >&2; exit 1; }
echo "estimate spike: base download ~3 min + merge ~4 min (vLLM install in parallel) + ~4.5 min vLLM start +" \
  "~6-10 min sampling; job ~22 min ~ \$$(calc() { "$PY" -c "print(round($1, 2))"; }; calc "22 / 60 * $PRICE_H200");" \
  "timeout $TIMEOUT caps it at \$$("$PY" -c "print(round(${TIMEOUT%m} / 60 * $PRICE_H200, 2))"). SFT $SFT_REPO@$SFT_REV"
if [ "$MODE" = --detach ]; then
  dir=/Users/admin/Projects/white/data/grpo_phase1/spike/_launch$([ "$TAG" = spike ] || echo "_$TAG")
  mkdir -p "$dir/code"
  rsync -a --delete ./halo_sport/ "$dir/code/halo_sport/"
  printf '%s\n' "REPO_COMMIT=$(git rev-parse HEAD)" "SFT_REV=$SFT_REV" "SUBMITTED_AT=$(date -u +%Y-%m-%dT%H:%M:%S)" > "$dir/run.env"
  CODE=$dir/code
fi
R=/tmp/run
OUT=/outputs/spike
out=$("$HF" jobs run "$MODE" --name spike-sft-v5 --flavor h200 --timeout "$TIMEOUT" --secrets HF_TOKEN \
  --label spike=sft-v5 -e HF_HOME=/tmp/hf \
  -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$SPIKE_IN:/spike:ro" -v "$BUCKET:/outputs" \
  "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
    test -f /workspace/halo_sport/jobs/spike.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
    test -f /spike/manifest.json || { echo 'spike inputs not mounted at /spike' >&2; exit 97; }
    mkdir -p $R $OUT; df -h /tmp
    ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 ) > /tmp/vllm_install.log 2>&1 &
    VLLM_PID=\$!
    python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); print('SEALED', json.dumps(m)[:300]); a=m['adapter']; print(s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*'])); open('$R/adapter_path','w').write('$R/sft-repo/' + a)\"
    ADAPTER=\$(cat $R/adapter_path); test -f \$ADAPTER/adapter_model.safetensors || { echo 'sealed SFT adapter not downloaded' >&2; exit 1; }
    python scripts/after_training/merge_peft_adapters.py --adapter_dir \$ADAPTER --output_dir $R/sft-merged --device_map auto
    test -f $R/sft-merged/config.json || { echo 'merge of base + SFT adapter failed' >&2; exit 1; }
    wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
    mkdir -p /tmp/sp_src && cp -r /workspace/halo_sport /tmp/sp_src/  # outside /workspace: no halo package
    cd /tmp/sp_src
    RC=0
    PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/sp_src /tmp/vllm/bin/python -m halo_sport.jobs.spike run --inputs /spike \
      --model $R/sft-merged --tokenizer $MODEL --out $R/raw $RUN_ARGS || RC=\$?
    tar czf $R/spike_raw.tgz -C $R raw || true
    echo SPIKE_RAW_B64_BEGIN; base64 -w 0 $R/spike_raw.tgz; echo; echo SPIKE_RAW_B64_END
    cp $R/spike_raw.tgz $OUT/ || true
    hf buckets cp $R/spike_raw.tgz $BUCKET/spike/${TAG}_raw.tgz || true
    sync; exit \$RC")
echo "$out"
if [ "$MODE" = --detach ]; then
  JOB_ID=$(grep -oE '[0-9a-f]{24}' <<< "$out" | head -1)
  echo "JOB spike-sft-v5 $JOB_ID https://huggingface.co/jobs/$NS/$JOB_ID"
fi
