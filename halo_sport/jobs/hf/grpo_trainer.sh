# Environmental GRPO trainer on 1x H200 (HF Jobs), paired with a vLLM server job in the same network group (alias
# vllm), the Phase 2 HF layout (launch_final.sh grpo) with the Phase 4 additions of modal/grpo.sh: per-arm reward
# weights, seed, STOP after a checkpoint, live STEP lines, adapter-only push + seal. When training ends (any exit),
# this job cancels its server job (SERVER_JOB) so no GPU idles; the server's own --timeout is the backstop.
# Placeholders (hf/launch_grpo.sh fills them):
#   __CFG__ __ARM__ __WEIGHTS__ __SEED__ __STEPS__ __STOP__ __SAVE__ __SFT_REPO__ __SFT_REV__ __REPO__ __SERVER_JOB__
# Data at /data (grpo.jsonl, final_manifest.json or pool_manifest.json).
set -uo pipefail
cd /workspace
test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted' >&2; exit 97; }
test -f /data/grpo.jsonl || { echo 'data not mounted at /data' >&2; exit 97; }
CFG_SRC=__CFG__; ARM=__ARM__; WEIGHTS='__WEIGHTS__'; SEED=__SEED__; STEPS=__STEPS__; STOP=__STOP__; SAVE=__SAVE__
SFT_REPO=__SFT_REPO__; SFT_REV=__SFT_REV__; REPO=__REPO__; SERVER_JOB=__SERVER_JOB__
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
URL=http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000
cancel_server() {
  python -c "
from huggingface_hub import HfApi
try:
    HfApi().cancel_job(job_id='$SERVER_JOB'); print('SERVER_CANCELLED $SERVER_JOB')
except Exception as e:
    print('SERVER_CANCEL_FAILED', type(e).__name__, e)
" || true
}
trap cancel_server EXIT
cp /data/*manifest*.json $O/ 2>/dev/null || true
sha256sum /data/grpo.jsonl $CFG_SRC | tee $O/inputs.sha256

python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)" || exit 1
AD=$(cat $R/adapter_path); test -f $AD/adapter_model.safetensors || exit 1
sha256sum $AD/adapter_model.safetensors | tee $O/parent_adapter.sha256
python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir $R/sft-merged --device_map auto || exit 1
test -f $R/sft-merged/config.json || exit 1
python -c "from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('$R/sft-merged'); print('tokenizer', len(t))"

CFG=$R/grpo.yaml; cp $CFG_SRC $CFG
[ -n "$WEIGHTS" ] && printf 'environment_kwargs:\n  weights: %s\n' "$WEIGHTS" >> $CFG
cp $CFG $O/grpo.yaml; grep -n 'environment_kwargs\|weights\|sync_weights\|lr_scheduler\|min_lr' $CFG || true
if grep -q '^max_grad_norm:' $CFG; then
  python -m halo_sport.jobs.clip_check $CFG 2>/dev/null | tee $O/clip_check.txt; [ ${PIPESTATUS[0]} = 0 ] || { echo 'CLIP_CHECK_FAILED: max_grad_norm not honored; stop' >&2; exit 96; }
fi
MAXGN=$(sed -n 's/^max_grad_norm: *//p' $CFG | head -1); MAXGN=${MAXGN:-0}

for i in $(seq 1 120); do curl -sf $URL/health >/dev/null && break; sleep 10; done
curl -sf $URL/health >/dev/null || { echo "server $URL not healthy after 20 min" >&2; exit 1; }
curl -s $URL/server_info > $O/server_info.json || true
echo "SERVER_UP $(date +%T) $URL"

[ "$REPO" != none ] && { python -m halo_sport.jobs.hub_sync preflight --repo $REPO || exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIST_NCCL_TIMEOUT_MINUTES=60 ENGINE_COMMIT=bb2bd150
export HUB_SYNC_SKIP="tokenizer.json,tokenizer_config.json,chat_template.jinja,processor_config.json,README.md,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin"
W=
if [ "$REPO" != none ]; then python -m halo_sport.jobs.hub_sync watch --repo $REPO --dir $R/grpo --stop-file $R/train_done --prefix '' & W=$!; fi
touch $O/train.log
( tail -F $O/train.log 2>/dev/null | python -u -c "
import ast, re, sys
n = 0
K = ('reward', 'reward/within_group_std', 'kl', 'entropy', 'outcome/valid', 'sampling/is_ess_frac', 'sampling/degenerate_group_frac', 'grad_norm', 'learning_rate', 'phase_time/sync_s', 'step_time', 'advantage/net_token_mass')
MAXGN = float('$MAXGN' or 0)
for line in sys.stdin:
    for part in line.split(chr(13)):
        m = re.search(r\"\\{'loss'.*\\}\", part)
        if m:
            n += 1
            try:
                d = ast.literal_eval(m.group(0))
                tot = sum(float(v) for k, v in d.items() if k.startswith('phase_time/') and k.endswith('_s') and '_max' not in k)
                clip = int(MAXGN > 0 and float(d.get('grad_norm', 0)) > MAXGN)
                inv = round((1 - float(d.get('outcome/valid', 1))) * 512)
                print('STEP', n, ' '.join(f'{k.split(\"/\")[-1]}={d[k]}' for k in K if k in d), f'clipped={clip} invalid={inv}', f'wall_s={tot:.1f}', flush=True)
            except Exception:
                print('STEP', n, part[:200], flush=True)
        elif re.search(r'Traceback|Error|error:|CUDA out of memory', part):
            print('TRAINLOG', part.strip()[:300], flush=True)
" ) &
echo "TRAIN_START $(date +%T)"
setsid torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py $CFG \
  --model_name_or_path=$R/sft-merged --model_name=$MODEL --max_steps=$STEPS --seed=$SEED --save_steps=$SAVE \
  --output_dir=$R/grpo --rollout_server_url=$URL > $O/train.log 2>&1 &
T=$!
RC=
while kill -0 $T 2>/dev/null; do
  if [ "$STOP" -lt "$STEPS" ] && [ -f $R/grpo/checkpoint-$STOP/trainer_state.json ] && [ -f $R/grpo/checkpoint-$STOP/adapter_model.safetensors ]; then
    sleep 30; echo "STOP_AT checkpoint-$STOP $(date +%T)"; kill -TERM -- -$T 2>/dev/null; sleep 20; kill -KILL -- -$T 2>/dev/null; RC=stopped; break
  fi
  sleep 10
done
wait $T; TRC=$?; RC=${RC:-$TRC}
echo "TRAIN_END rc=$RC $(date +%T)"
cancel_server
grep -E "Traceback|Error" $O/train.log | tail -20 || true
LAST=$(ls -d $R/grpo/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$LAST" ] && cp $LAST/trainer_state.json $O/trainer_state.json && python -m halo_sport.jobs.hub_sync summary --trainer-state $LAST/trainer_state.json | tail -5 || true
for C in $R/grpo/checkpoint-*; do [ -d $C ] && mkdir -p $O/ckpt && cp $C/adapter_config.json $O/ckpt/$(basename $C).adapter_config.json && sha256sum $C/adapter_model.safetensors | tee -a $O/adapter_sha256.txt; done || true
touch $R/train_done
if [ "$REPO" != none ] && [ -n "$LAST" ]; then
  [ -n "$W" ] && { wait $W || echo 'WARNING: a checkpoint push during training failed; the final push covers it' >&2; }
  python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/grpo || exit 1
  python -m halo_sport.jobs.hub_sync seal --repo $REPO --meta stage=grpo-p4 --meta candidate=gemma4 --meta engine_commit=bb2bd150 \
    --meta sft_repo=$SFT_REPO --meta sft_revision=$SFT_REV --meta steps=$STEPS --meta stop=$STOP --meta seed=$SEED --meta arm=$ARM \
    --meta weights="$WEIGHTS" --meta config=$CFG_SRC --meta platform=hf-jobs-2xh200 \
    --meta pool_sha256=$(sha256sum /data/grpo.jsonl | cut -c1-64) --meta trainer_exit=$RC --out $R/verified.json || exit 1
  cp $R/verified.json $O/grpo_verified.json
fi
[ -n "$LAST" ] || { echo 'no checkpoint written' >&2; exit 1; }
case "$RC" in 0|stopped) echo "GRPO_JOB_DONE $(basename $LAST)";; *) exit 1;; esac
