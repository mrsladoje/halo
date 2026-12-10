# HF Jobs copy of modal/grpo_eval.sh (Phase 4), plus: an arm `parent:sft:0:0` evaluates the merged SFT parent itself
# (pilot baseline), and suite cp = unhinted stake copy only (copy5d at /ev/s2 and copy5e at /ev/c5e, 3 seeds).
# Development evaluation of sealed GRPO checkpoints on 1x H200 (Modal, HALO_IMAGE=train): the Modal port of
# launch_final.sh evalfinal. Merges the sealed SFT parent once into /tmp/run/sft-merged (the base path every GRPO
# adapter of this parent names), merges each checkpoint on top, and runs the chosen suites on stock vLLM 0.32.0
# (vllm_env.sh, the Gate 2 install), weights on the container disk only. Inputs at /ev: gate2/ (gate2-v4 +
# base_raw/, base answers reused), spike/ (football dev suite, frozen proxy_dice), s2/ (paired intervention suite,
# unhinted stake copy, shared-prefix probe). Placeholders:
#   __SFT_REPO__ / __SFT_REV__  sealed SFT parent of every checkpoint below
#   __ARMS__     space-separated label:repo:revision:step entries (revision: the sealed commit, 40 characters)
#   __SUITES__   comma list of g2, sp, s2, pv (pv: the pool validation split at /ev/pv, sampled with __PV_PLAN__)
#   __PV_PLAN__  spike.py --plan for pv, e.g. poolval:4:42:0.8 (4 answers at the rollout temperature)
# Phase 4 additions: an arm may end in :<suites joined by +> (its own suite list); step "sft" = a standalone sealed SFT
# adapter (repo@rev, merged on the base); suite cf = copy_fresh at /ev/cf, c5 = copy5e only (/ev/c5e).
# Step 3 (v5g) suites: cf2 = copy_fresh2 (/ev/cf2), cf3 = copy_fresh3 (/ev/cf3), dx = dicex + dc32 (/ev/dx),
# pe = proxy_dice (spike set e only, /ev/spike), spx = shared_prefix only (/ev/s2).
set -uo pipefail
cd /workspace
SFT_REPO=__SFT_REPO__; SFT_REV=__SFT_REV__; ARMS="__ARMS__"; SUITES=__SUITES__; PV_PLAN='__PV_PLAN__'
case ",$SUITES," in *,pv,*) test -f /ev/pv/manifest.json || { echo 'pool validation inputs not mounted at /ev/pv' >&2; exit 97; };; esac
case ",$SUITES," in *,cp,*) test -f /ev/s2/copy5d.jsonl && test -f /ev/c5e/copy5d.jsonl || { echo 'copy inputs not mounted at /ev/s2 + /ev/c5e' >&2; exit 97; };; esac
case ",$SUITES," in *,g2,*|*,sp,*|*,s2,*) test -f /ev/gate2/dev_rows.jsonl && test -f /ev/spike/manifest.json && test -f /ev/s2/manifest.json || { echo 'eval inputs not mounted at /ev' >&2; exit 97; };; esac
MODEL=google/gemma-4-26B-A4B-it
R=/tmp/run; O=$HALO_OUT; mkdir -p $R $O
SERVE='--moe-backend triton --max-model-len 4096'
SEEDS=42+43+44
( source /workspace/halo_sport/jobs/modal/vllm_env.sh ) > $O/vllm_install.log 2>&1 &
VP=$!
python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)" || exit 1
python scripts/after_training/merge_peft_adapters.py --adapter_dir $(cat $R/adapter_path) --output_dir $R/sft-merged --device_map auto || exit 1
test -f $R/sft-merged/config.json || { echo 'SFT merge failed' >&2; exit 1; }
wait $VP || { tail -30 $O/vllm_install.log; exit 1; }
source /workspace/halo_sport/jobs/modal/vllm_env.sh >> $O/vllm_install.log 2>&1
echo "EVAL setup done $(date +%T)"
ALL_SUITES=$SUITES
for X in $ARMS; do
  IFS=: read -r A REPO REV S ARM_SUITES <<< "$X"
  SUITES=${ARM_SUITES:-$ALL_SUITES}; SUITES=${SUITES//+/,}
  echo "EVAL_SUITES $A $SUITES"
  echo "EVAL_ARM $A $REPO@$REV checkpoint-$S $(date +%T)"
  mkdir -p $O/$A
  if [ "$A" = parent ]; then M=$R/sft-merged; REPO=$SFT_REPO; REV=$SFT_REV; elif [ "$S" = sft ]; then
    python -c "import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$REPO', '_verified.json', revision='$REV'))); a=m['adapter']; s('$REPO', revision='$REV', local_dir='$R/alt-$A', allow_patterns=[a + '/*']); open('$R/alt-$A.path','w').write('$R/alt-$A/' + a)" || { echo "EVAL_RC $A download 1"; continue; }
    sha256sum $(cat $R/alt-$A.path)/adapter_model.safetensors | tee $O/$A/adapter_sha256.txt
    python scripts/after_training/merge_peft_adapters.py --adapter_dir $(cat $R/alt-$A.path) --output_dir $R/m-$A --device_map auto; echo "EVAL_RC $A merge $?"
    M=$R/m-$A
  else
    python -c "from huggingface_hub import snapshot_download as s; print(s('$REPO', revision='$REV', local_dir='$R/grpo-$A', allow_patterns=['checkpoint-$S/*']))" || { echo "EVAL_RC $A download 1"; continue; }
    AD=$R/grpo-$A/checkpoint-$S
    sha256sum $AD/adapter_model.safetensors | tee $O/$A/adapter_sha256.txt
    grep -o '"base_model_name_or_path": *"[^"]*"' $AD/adapter_config.json
    python scripts/after_training/merge_peft_adapters.py --adapter_dir $AD --output_dir $R/m-$A --device_map auto; echo "EVAL_RC $A merge $?"
    M=$R/m-$A
  fi
  test -f $M/config.json || continue
  ( cd /tmp/src
    case ",$SUITES," in *,g2,*)
      $PYV -m halo_sport.jobs.gate2 run --inputs /ev/gate2 --base $MODEL --tokenizer $MODEL --sft $M --sft-repo $REPO \
        --sft-revision $REV --serve-args "$SERVE" --out $O/$A/g2 --base-raw /ev/gate2/base_raw; echo "EVAL_RC $A gate2 $?";; esac
    case ",$SUITES," in *,sp,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $M --tokenizer $MODEL --out $O/$A/sp; echo "EVAL_RC $A spike $?";; esac
    case ",$SUITES," in *,s2,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/s2 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "pairs5d:1:$SEEDS,copy5d:1:$SEEDS,shared_prefix:1:$SEEDS" --out $O/$A/s2; echo "EVAL_RC $A s2 $?";; esac
    case ",$SUITES," in *,cp,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/s2 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cp5d; echo "EVAL_RC $A cp5d $?"
      $PYV -m halo_sport.jobs.spike run --inputs /ev/c5e --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cp5e; echo "EVAL_RC $A cp5e $?";; esac
    case ",$SUITES," in *,cf,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/cf --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cf; echo "EVAL_RC $A cf $?";; esac
    case ",$SUITES," in *,c5,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/c5e --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cp5e; echo "EVAL_RC $A cp5e $?";; esac
    case ",$SUITES," in *,cf2,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/cf2 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cf2; echo "EVAL_RC $A cf2 $?";; esac
    case ",$SUITES," in *,cf3,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/cf3 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "copy5d:1:$SEEDS" --out $O/$A/cf3; echo "EVAL_RC $A cf3 $?";; esac
    case ",$SUITES," in *,dx,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/dx --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "dicex:1:$SEEDS,dc32:1:$SEEDS" --out $O/$A/dx; echo "EVAL_RC $A dx $?";; esac
    case ",$SUITES," in *,pe,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $M --tokenizer $MODEL --plan "e:1:$SEEDS" \
        --out $O/$A/sp; echo "EVAL_RC $A pe $?";; esac
    case ",$SUITES," in *,spx,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/s2 --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "shared_prefix:1:$SEEDS" --out $O/$A/spx; echo "EVAL_RC $A spx $?";; esac
    case ",$SUITES," in *,pv,*)
      $PYV -m halo_sport.jobs.spike run --inputs /ev/pv --model $M --tokenizer $MODEL --serve-args "$SERVE" \
        --plan "$PV_PLAN" --out $O/$A/pv; echo "EVAL_RC $A pv $?";; esac
  )
  [ "$A" = parent ] || rm -rf $R/m-$A $R/grpo-$A $R/alt-$A
done
echo "EVAL done $(date +%T)"; { ls -R $O | head -80; } || true
