# Environmental GRPO on one Modal container with 2x H200 (HALO_IMAGE=grpo, HALO_GPU=H200:2): Halo's patched vLLM
# 0.32.0 server (the vllm-0.32.0-1.3.0 file system at /opt/vr) on GPU 0, the Halo 1.3.0 trainer on GPU 1. Same
# commands, flags and config as the Hugging Face Jobs launcher (launch_final.sh grpo), which ran them on two hosts.
# Placeholders, replaced before launch (modal/launch_grpo.sh):
#   __CFG__      GRPO config (halo_sport/jobs/grpo_phase2_gemma4.yaml for the phase 2 replication)
#   __ARM__      full | choice   (choice appends environment_kwargs.choice_only: true, as launch_final.sh does)
#   __WEIGHTS__  "" or a flow mapping for environment_kwargs.weights, for example {audit: 0}
#   __SEED__     training seed (--seed)
#   __STEPS__    schedule length (--max_steps: the cosine runs over it)
#   __STOP__     stop after the checkpoint of this step (= __STEPS__ to run the whole schedule)
#   __SAVE__     save_steps
#   __SFT_REPO__ / __SFT_REV__  sealed SFT parent (repo, full revision)
#   __REPO__     new adapter repo for this run, or "none" (smoke: nothing pushed)
# Data at /data (grpo.jsonl, final_manifest.json, run.json).
set -euo pipefail
cd /workspace
test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted' >&2; exit 97; }
test -f /data/grpo.jsonl && test -f /data/final_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
test -x /opt/vr/usr/bin/python3.12 || { echo 'vLLM file system missing at /opt/vr (HALO_IMAGE=grpo?)' >&2; exit 97; }
CFG_SRC=__CFG__; ARM=__ARM__; WEIGHTS='__WEIGHTS__'; SEED=__SEED__; STEPS=__STEPS__; STOP=__STOP__; SAVE=__SAVE__
SFT_REPO=__SFT_REPO__; SFT_REV=__SFT_REV__; REPO=__REPO__
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
cp /data/final_manifest.json /data/run.json $O/
sha256sum /data/grpo.jsonl $CFG_SRC | tee $O/inputs.sha256
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee $O/gpus.txt

# --- vLLM server on GPU 0, from /opt/vr, with the vLLM image's own environment (its Docker ENV, paths under /opt/vr).
VR=/opt/vr
# cd /tmp and python -P: /workspace holds the trainer's own `halo` package, which must not shadow the image's
# nccl_compat shim (halo.weight_sync.transport.nccl_library = vLLM's pynccl_wrapper); a shadowed shim fails the first
# sync with "expected ncclUniqueId instance instead of ncclUniqueId" (Modal smoke, Dec 9).
vr() (
  cd /tmp || exit 1
  exec env -i HOME=/root TERM=dumb PATH=$VR/usr/local/cuda/bin:$VR/usr/local/bin:$VR/usr/bin:/usr/bin:/bin \
    PYTHONHOME=$VR/usr PYTHONPATH=$VR/opt/vllm_patches:$VR/opt/nccl_compat PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:$VR/usr/local/cuda/lib64 CUDA_HOME=$VR/usr/local/cuda \
    VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    VLLM_NCCL_SO_PATH=$VR/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2 \
    VLLM_USAGE_SOURCE=production-docker-image VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    HF_HOME=/cache/hf HF_TOKEN="${HF_TOKEN:-}" TRITON_CACHE_DIR=/tmp/vr-triton XDG_CACHE_HOME=/tmp/vr-cache \
    CUDA_VISIBLE_DEVICES=0 "$@"
)
vr $VR/usr/bin/python3.12 -P -c 'import sys, vllm, vllm.envs as e; import halo.weight_sync.transport.nccl_library as n; print("server vllm", vllm.__version__, "patches", e.VLLM_HALO_PATCHES, "nccl shim", n.__file__); assert "/opt/vr/opt/nccl_compat/" in n.__file__' | tee $O/server_identity.txt
SERVE_ARGS=(serve $MODEL --port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs --enable-prefix-caching --max-model-len 4096
  --moe-backend triton --reasoning-parser gemma4 --chat-template /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja)
echo "SERVER_START $(date +%T)"
vr $VR/usr/bin/python3.12 -P -c 'import sys; from vllm.entrypoints.cli.main import main; sys.argv[0] = "vllm"; sys.exit(main())' \
  "${SERVE_ARGS[@]}" > $O/server.log 2>&1 &
SERVER=$!
cleanup() { kill $SERVER 2>/dev/null || true; sleep 3; kill -9 $SERVER 2>/dev/null || true; }
trap cleanup EXIT

# --- merged SFT parent on GPU 1 while the server loads (the trainer's train-begin sync pushes it to the server).
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)"
AD=$(cat $R/adapter_path); test -f $AD/adapter_model.safetensors
sha256sum $AD/adapter_model.safetensors | tee $O/parent_adapter.sha256
CUDA_VISIBLE_DEVICES=1 python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir $R/sft-merged --device_map auto
test -f $R/sft-merged/config.json
python -c "from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('$R/sft-merged'); print('tokenizer', len(t))"

# --- config: the arm's environment_kwargs, as launch_final.sh writes them.
CFG=$R/grpo.yaml; cp $CFG_SRC $CFG
if [ "$ARM" = choice ]; then printf 'environment_kwargs:\n  choice_only: true\n' >> $CFG
elif [ -n "$WEIGHTS" ]; then printf 'environment_kwargs:\n  weights: %s\n' "$WEIGHTS" >> $CFG
elif [ "$ARM" != full ]; then echo "ARM must be full or choice" >&2; exit 2; fi
cp $CFG $O/grpo.yaml; grep -n 'environment_kwargs\|choice_only\|weights\|^seed' $CFG || true

for i in $(seq 1 120); do curl -sf localhost:8000/health >/dev/null && break; kill -0 $SERVER 2>/dev/null || { echo 'server died' >&2; tail -60 $O/server.log; exit 1; }; sleep 10; done
curl -sf localhost:8000/health >/dev/null || { echo 'server not healthy after 20 min' >&2; tail -60 $O/server.log; exit 1; }
curl -s localhost:8000/server_info > $O/server_info.json || true
echo "SERVER_UP $(date +%T)"

[ "$REPO" != none ] && python -m halo_sport.jobs.hub_sync preflight --repo $REPO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIST_NCCL_TIMEOUT_MINUTES=60 ENGINE_COMMIT=bb2bd150
export HUB_SYNC_SKIP="tokenizer.json,tokenizer_config.json,chat_template.jinja,processor_config.json,README.md,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin"
W=
if [ "$REPO" != none ]; then python -m halo_sport.jobs.hub_sync watch --repo $REPO --dir $R/grpo --stop-file $R/train_done --prefix '' & W=$!; fi
# Live progress in the Modal log: each step's record (step, reward, KL, step time) and every error line of both logs.
touch $O/train.log
( tail -F $O/train.log 2>/dev/null | python -u -c "
import ast, re, sys
n = 0
for line in sys.stdin:
    for part in line.split(chr(13)):
        m = re.search(r\"\\{'loss'.*\\}\", part)
        if m:
            n += 1
            try:
                d = ast.literal_eval(m.group(0))
                print('STEP', n, ' '.join(f'{k}={d[k]}' for k in ('reward', 'reward/within_group_std', 'kl', 'entropy', 'outcome/valid', 'step_time') if k in d), flush=True)
            except Exception:
                print('STEP', n, part[:200], flush=True)
        elif re.search(r'Traceback|Error|error:|CUDA out of memory', part):
            print('TRAINLOG', part.strip()[:300], flush=True)
" ) &
( tail -F $O/server.log 2>/dev/null | grep --line-buffered -E "Traceback|Error|error:|out of memory" | sed -u 's/^/SERVERLOG /' ) &
echo "TRAIN_START $(date +%T)"
set +e
CUDA_VISIBLE_DEVICES=1 setsid torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py $CFG \
  --model_name_or_path=$R/sft-merged --model_name=$MODEL --max_steps=$STEPS --seed=$SEED --save_steps=$SAVE \
  --output_dir=$R/grpo --rollout_server_url=http://localhost:8000 > $O/train.log 2>&1 &
T=$!
# Stop after checkpoint-$STOP is complete (the schedule still runs over $STEPS, as the phase 3 plan's step-60 arms ask).
RC=
while kill -0 $T 2>/dev/null; do
  if [ "$STOP" -lt "$STEPS" ] && [ -f $R/grpo/checkpoint-$STOP/trainer_state.json ] && [ -f $R/grpo/checkpoint-$STOP/adapter_model.safetensors ]; then
    sleep 30; echo "STOP_AT checkpoint-$STOP $(date +%T)"; kill -TERM -- -$T 2>/dev/null; sleep 20; kill -KILL -- -$T 2>/dev/null; RC=stopped; break
  fi
  sleep 10
done
wait $T; TRC=$?; RC=${RC:-$TRC}
set -e
echo "TRAIN_END rc=$RC $(date +%T)"
grep -E "Traceback|Error" $O/train.log | tail -20 || true
LAST=$(ls -d $R/grpo/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$LAST" ] && cp $LAST/trainer_state.json $O/trainer_state.json && python -m halo_sport.jobs.hub_sync summary --trainer-state $LAST/trainer_state.json | tail -5 || true
for C in $R/grpo/checkpoint-*; do [ -d $C ] && mkdir -p $O/ckpt && cp $C/adapter_config.json $O/ckpt/$(basename $C).adapter_config.json && sha256sum $C/adapter_model.safetensors | tee -a $O/adapter_sha256.txt; done || true
touch $R/train_done
if [ "$REPO" != none ]; then
  [ -n "$W" ] && { wait $W || echo 'WARNING: a checkpoint push during training failed; the final push covers it' >&2; }
  python -m halo_sport.jobs.hub_sync push --repo $REPO --dir $R/grpo
  python -m halo_sport.jobs.hub_sync seal --repo $REPO --meta stage=grpo-p4 --meta candidate=gemma4 --meta engine_commit=bb2bd150 \
    --meta sft_repo=$SFT_REPO --meta sft_revision=$SFT_REV --meta steps=$STEPS --meta stop=$STOP --meta seed=$SEED --meta arm=$ARM \
    --meta weights="$WEIGHTS" --meta config=$CFG_SRC --meta platform=modal-h200x2 \
    --meta pool_sha256=$(sha256sum /data/grpo.jsonl | cut -c1-64) --meta trainer_exit=$RC --out $R/verified.json
  cp $R/verified.json $O/grpo_verified.json
fi
[ -n "$LAST" ] || { echo 'no checkpoint written' >&2; exit 1; }
case "$RC" in 0|stopped) echo "GRPO_JOB_DONE $(basename $LAST)";; *) exit 1;; esac
