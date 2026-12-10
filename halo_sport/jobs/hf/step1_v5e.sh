# Phase 4 Step 1 on one warm HF Jobs H200 (phase4_hf_prompt.md): sft-v5e, then every Step 1 evaluation in the same job.
#   0. CPU check of the RL v3 config keys in this image (Halo's own parser; LR at steps 0..90 under cosine_with_min_lr)
#   1. modal/sft_v5e.sh with TAG=v5e: continuation of the sealed sft-v5d (sft_schema_gemma4.yaml, lr 3e-5), pushes the
#      delta and the joined adapter (adapters only) to a new repo and seals it (hub_sync: sizes + SHA-256)
#   2. modal/sft_eval_p4.sh TAG=v5e: copy5e, s2 (pairs5d, copy5d, shared_prefix), Gate 2 gate2-v4, spike suite (+ proxy_dice)
#   3. modal/sft_eval_p4.sh TAG=v5d: copy5e only (paired comparison point of the parent rule)
# Inputs: /data = data/final/bb2bd150-s138-gemma4-v5e, /ev = data/phase4/ev_p4, /cfg = halo_sport/jobs (code snapshot).
set -uo pipefail
cd /workspace
O=$HALO_OUT; mkdir -p $O
J=/workspace/halo_sport/jobs

echo "CFGCHECK_START $(date +%T)"
python - > $O/cfgcheck.txt 2>&1 <<'PY'
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args
import halo_sport.env as env
env.register()
sys.argv = ["x", "/workspace/halo_sport/jobs/grpo_v3_gemma4.yaml", "--output_dir=/tmp/cfgcheck"]
args, env_cfg, async_cfg, grpo, model, dist = parse_script_args(
    EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments)
print("sync_weights_every_n_steps", async_cfg.sync_weights_every_n_steps)
print("train_on_sampled_tokens", async_cfg.train_on_sampled_tokens)
print("vllm_importance_sampling_correction", getattr(grpo, "vllm_importance_sampling_correction", None))
print("lr_scheduler_type", grpo.lr_scheduler_type, "kwargs", grpo.lr_scheduler_kwargs, "max_steps", grpo.max_steps,
      "save_steps", grpo.save_steps, "seed", grpo.seed, "test_size", getattr(args, "test_size", None))
import torch
from transformers import get_scheduler
opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=grpo.learning_rate)
sch = get_scheduler(grpo.lr_scheduler_type, opt, num_warmup_steps=grpo.warmup_steps, num_training_steps=90,
                    scheduler_specific_kwargs=grpo.lr_scheduler_kwargs or {})
lrs = []
for s in range(91):
    lrs.append(sch.get_last_lr()[0]); opt.step(); sch.step()
print("LR", {s: f"{lrs[s]:.3e}" for s in (0, 1, 3, 15, 30, 45, 60, 75, 89, 90)})
print("LR_MIN_INSIDE_RUN", f"{min(lrs[3:90]):.3e}", "ratio", round(min(lrs[3:90]) / grpo.learning_rate, 4))
print("CFGCHECK_OK")
PY
echo "CFGCHECK_RC $?"; cat $O/cfgcheck.txt | tail -12

echo "STEP1_SFT_START $(date +%T)"
sed -e 's|__TAG__|v5e|' $J/modal/sft_v5e.sh > /tmp/sft.sh
HALO_OUT=$O/sft bash /tmp/sft.sh
RC=$?
echo "STEP1_SFT_RC $RC $(date +%T)"
[ $RC = 0 ] || exit 1

for T in v5e v5d; do
  rm -rf /tmp/run/repo /tmp/run/merged /tmp/run/adapter_path
  sed -e "s|__TAG__|$T|" $J/modal/sft_eval_p4.sh > /tmp/ev_$T.sh
  echo "STEP1_EVAL_START $T $(date +%T)"
  HALO_OUT=$O/ev_$T bash /tmp/ev_$T.sh
  echo "STEP1_EVAL_RC $T $? $(date +%T)"
done
# Small raw outputs as one tarball in the bucket too (the mount has dropped large files before).
tar czf /tmp/step1_out.tgz -C $O ev_v5e ev_v5d 2>/dev/null && cp /tmp/step1_out.tgz $O/ || true
echo "STEP1_DONE $(date +%T)"
