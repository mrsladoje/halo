#!/usr/bin/env bash
# Final SFT (PRD §6.4 Stage 1) and GRPO phase 1 (§6.4 Stage 2) on Hugging Face Jobs, for one candidate per call.
#
#   ROWS=<corpus rows.jsonl> STEPS=<n> DATA=<dir> ENGINE_COMMIT=<sha> launch_final.sh data          # CPU, this machine
#   ENGINE_COMMIT=<sha> [REPLAY=<dir>]        launch_final.sh plain  <gemma4|qwen36>   # 1x H200: base model writes
#                                                               the plain football answers (vLLM), filter, push to a repo
#   ENGINE_COMMIT=<sha> [REPLAY=<dir>]        launch_final.sh plain-fetch <cand>        # laptop: verify, download
#   DATA=<dir> ENGINE_COMMIT=<sha>            launch_final.sh sft    <gemma4|qwen36>   # 1x H200: SFT, merge, push
#   DATA=<dir> ENGINE_COMMIT=<sha> STEPS=<n>  launch_final.sh grpo   <gemma4|qwen36>   # 2x 1x H200: vLLM + trainer
#   DATA=<dir> ENGINE_COMMIT=<sha> [STEPS=n]  launch_final.sh verify <gemma4|qwen36>   # laptop: list repos, check sizes
#   DATA=<dir> ENGINE_COMMIT=<sha> [G2_INPUTS=<dir>] launch_final.sh gate2 <cand>  # 1x H200: base, then the sealed SFT
#                                    model on vLLM 0.32.0: development set, leakage, MMLU 500, IFEval 541 (Gate 2)
#
# DRY RUN BY DEFAULT: `hf jobs run --dry-run` prints the job spec, submits nothing and costs nothing. SUBMIT=1 submits,
# prints the job IDs, and 2 minutes later checks that each job is RUNNING and that its log grows.
#
# Weights never go through the bucket mount (Dec 8: it dropped every large file of both Gate 1d SFT jobs, which still
# ended COMPLETED). Every weight directory goes to a private model repo with halo_sport/jobs/hub_sync.py: upload, list
# the repo, compare file count, sizes and SHA-256 with the local files, exit 1 on any mismatch; `seal` writes
# _verified.json only after every part passed. Only small files (manifests, trainer_state, marker) go to /outputs.
#   SFT repo:  $NS/halo-final-<cand>-sft-<engine 8>    root = merged model; sft-adapter/; checkpoints/checkpoint-*;
#              meta/ (final_manifest.json, run.json); _manifests/; _verified.json
#   GRPO repo: $NS/halo-final-<cand>-grpo1-<engine 8>  checkpoint-* (pushed during training, every 25 steps), the
#              final output dir; _manifests/; _verified.json
# The GRPO server and trainer load the merged SFT model from the SFT repo at the revision of its seal, never from the
# bucket mount; `grpo` refuses an SFT repo without _verified.json (dry run: warns and uses main).
#
# Replay rows (PRD §6.4 Stage 1): `data` takes PLAIN=<plain rows> and GENERAL=<general.jsonl> (optional; make_replay.py
# builds them in REPLAY, default /Users/admin/Projects/white/data/replay). PLAIN is the `plain` stage's output
# ($REPLAY/plain_answers_<cand>.jsonl, from `plain-fetch`), or $REPLAY/plain_template.jsonl if that stage fails.
# Env: DATA (required except plain), ENGINE_COMMIT (required), STEPS (data, grpo), ROWS (data), SEED (data), SUBMIT=1, FORCE=1
# (replace a sealed repo), SFT_TIMEOUT / GRPO_TIMEOUT (default: from the measured step times below), HF, PY.
set -euo pipefail

STAGE=${1:?stage: data, plain, plain-fetch, general, sft, gate2, grpo or verify}
CAND=${2:-}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
HUBPY=${HUBPY:-$(dirname "$HF")/python}  # has huggingface_hub; runs hub_sync.py verify on this machine
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
REPLAY=${REPLAY:-/Users/admin/Projects/white/data/replay}
case "$STAGE" in plain|plain-fetch|general) DATA=${DATA:-$REPLAY} ;; esac
DATA=${DATA:?set DATA to the final data dir (sft.jsonl, grpo.jsonl, final_manifest.json)}
ENGINE_COMMIT=${ENGINE_COMMIT:?set ENGINE_COMMIT to the engine commit the corpus was generated at}
ENG8=${ENGINE_COMMIT:0:8}
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
FORCE_FLAG=
[ "${FORCE:-0}" = 1 ] && FORCE_FLAG=--force
cd "$(git rev-parse --show-toplevel)"
CODE=.

# Measured (Gate 1d sft stage, 1,500 rows = 30 steps; Gate 1c GRPO smoke, 10 steps, wall time between steps).
ROWS_PER_SFT_STEP=12  # gradient accumulation 4 (Gate 1d rerun: 7,588 rows = 609 steps)
PRICE_H200=5.00  # $/h, `hf jobs hardware`, Dec 8
case "$CAND" in
  gemma4)
    MODEL=google/gemma-4-26B-A4B-it SFT_S=2.0 GRPO_S=34
    SERVE=(--moe-backend triton --reasoning-parser gemma4 --chat-template /jinja-templates/gemma4/gemma4-reasoning-effort.jinja) ;;
  qwen36)
    MODEL=Qwen/Qwen3.6-35B-A3B SFT_S=2.5 GRPO_S=39
    SERVE=(--moe-backend triton --reasoning-parser qwen3 --chat-template /jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja) ;;
  "") [ "$STAGE" = data ] || { echo "candidate: gemma4 or qwen36" >&2; exit 2; } ;;
  *) echo "unknown candidate $CAND (gemma4 or qwen36)" >&2; exit 2 ;;
esac
# SFT_TAG (for example e2) names a separate SFT run and its repo; every stage (sft, gate2, grpo) uses the same one.
# EPOCHS: SFT epochs (PRD §6.4 Stage 1: a second epoch only when the measured yield is below the target row count).
SFT_REPO=$NS/halo-final-$CAND-sft${SFT_TAG:+-$SFT_TAG}-$ENG8
EPOCHS=${EPOCHS:-1}
# INIT_SFT_REPO + INIT_SFT_REV: an SFT continuation (sft-v5b): the job merges that sealed adapter into the base,
# trains SFT_CFG's LoRA on the merged model, and pushes the exact join of both adapters (halo_sport/join_adapters.py).
INIT_SFT_REPO=${INIT_SFT_REPO:-}
INIT_SFT_REV=${INIT_SFT_REV:-}
# SFT_CFG: the SFT config (default the final one; SFT v3: halo_sport/jobs/sft_v3_gemma4.yaml with SFT_TAG=v3 EPOCHS=2).
SFT_CFG=${SFT_CFG:-halo_sport/jobs/sft_final_$CAND.yaml}
case "$STAGE" in sft|all) [ -f "$SFT_CFG" ] || { echo "no SFT config $SFT_CFG" >&2; exit 2; } ;; esac
# ARM=choice: the choice-only reward arm (PRD §6.4 reward comparison, analysis_plan P1): same sealed SFT model, pool,
# seed and STEPS as the full arm; only environment_kwargs.choice_only differs; its own adapter repo.
ARM=${ARM:-full}
# GRPO_CFG: the GRPO config (default the phase 1 one; the arms after the smoke: halo_sport/jobs/grpo_phase1_v2_gemma4.yaml).
GRPO_CFG=${GRPO_CFG:-halo_sport/jobs/grpo_phase1_$CAND.yaml}
case "$ARM" in full) ARM_SFX= ;; choice) ARM_SFX=-choice ;; *) echo "ARM must be full or choice" >&2; exit 2 ;; esac
# GRPO_TAG (for example v2): a new adapter repo, so the partial repos of an earlier launch stay untouched.
GRPO_REPO=$NS/halo-final-$CAND-grpo1${GRPO_TAG:-}$ARM_SFX-$ENG8
PLAIN_REPO=$NS/halo-final-$CAND-plain-$ENG8
OUT=/outputs/final/$ENG8/$CAND
RL_FLAGS=(--port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs --enable-prefix-caching --max-model-len 4096)
# Qwen3.6: tilelang for the gated delta rule's backward, then the image's own torch/triton/NVIDIA wheels back (NCCL
# 2.31.2), exactly as Gate 1c's fix 8533a636.
PREP=true
[ "$CAND" = qwen36 ] && PREP="pip list --format=freeze | grep -E '^(torch|triton|nvidia-)' > /tmp/pin.txt && pip install -q tilelang && pip install -q --no-deps -r /tmp/pin.txt && python -c 'import torch; print(\"NCCL\", torch.cuda.nccl.version())'"

manifest_get() { "$PY" -c "import json,sys; print(json.load(open('$DATA/final_manifest.json'))[sys.argv[1]])" "$1"; }
minutes() { "$PY" -c "import math; print(math.ceil($1))"; }
calc() { "$PY" -c "print(round($1, 2))"; }

need_data() {
  for f in sft.jsonl grpo.jsonl final_manifest.json run.json; do
    [ -f "$DATA/$f" ] || { echo "no $DATA/$f: run the data stage first" >&2; exit 1; }
  done
}

# SUBMIT=1: freeze the code the jobs mount, so later edits do not change a running job.
snapshot() {
  local dir=$DATA/_launch/$1-$CAND
  mkdir -p "$dir/code"
  rsync -a --delete ./halo_sport/ "$dir/code/halo_sport/"
  rsync -a --delete ./jinja-templates/ "$dir/code/jinja-templates/"
  printf '%s\n' "REPO_COMMIT=$(git rev-parse HEAD)" "ENGINE_COMMIT=$ENGINE_COMMIT" "CAND=$CAND" "STEPS=${STEPS:-}" \
    "SUBMITTED_AT=$(date -u +%Y-%m-%dT%H:%M:%S)" > "$dir/run.env"
  CODE=$dir/code
}

# Submit one job (args after the name go to `hf jobs run`); prints the output and sets JOB_ID on SUBMIT=1.
JOB_ID=
run_job() {
  local name=$1 out
  shift
  out=$("$HF" jobs run "$MODE" --name "$name" "$@")
  echo "$out"
  JOB_ID=
  if [ "$MODE" = --detach ]; then
    JOB_ID=$(grep -oE '[0-9a-f]{24}' <<< "$out" | head -1)
    [ -n "$JOB_ID" ] || { echo "no job id in the submit output of $name" >&2; exit 1; }
    echo "JOB $name $JOB_ID https://huggingface.co/jobs/$NS/$JOB_ID"
  fi
}

job_stage() { "$HF" jobs inspect "$1" --json | "$PY" -c "import json,sys; d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d; s=d['status']; print(s['stage'] if isinstance(s,dict) else s)"; }
log_bytes() { "$HF" jobs logs "$1" 2>/dev/null | wc -c | tr -d ' '; }

# 2 minutes after submit: each job must be RUNNING (up to 8 more minutes of SCHEDULING allowed) and its log must grow.
check_jobs() {
  local bad=0 id st a b
  echo "check in 2 min: $*" >&2
  sleep 120
  for id in "$@"; do
    st=$(job_stage "$id")
    for _ in $(seq 16); do
      [ "$st" = SCHEDULING ] || break
      sleep 30
      st=$(job_stage "$id")
    done
    if [ "$st" != RUNNING ]; then
      echo "CHECK FAILED $id: stage $st, not RUNNING. Logs: $HF jobs logs $id" >&2
      bad=1
      continue
    fi
    a=$(log_bytes "$id")
    sleep 60
    b=$(log_bytes "$id")
    if [ "$b" -gt "$a" ]; then
      echo "CHECK OK $id: RUNNING, log grew $a -> $b bytes in 60 s"
    else
      echo "CHECK FAILED $id: RUNNING but the log did not grow in 60 s ($a bytes). Logs: $HF jobs logs $id" >&2
      bad=1
    fi
  done
  return $bad
}

case "$STAGE" in
  data)
    ROWS=${ROWS:?set ROWS to the corpus rows.jsonl}
    STEPS=${STEPS:?set STEPS to the planned GRPO phase 1 steps (pool = STEPS x 16 / 2)}
    mkdir -p "$DATA"
    "$PY" -m halo_sport.jobs.make_final_data --rows "$ROWS" --steps "$STEPS" --engine-commit "$ENGINE_COMMIT" \
      ${SEED:+--seed "$SEED"} ${PLAIN:+--plain "$PLAIN"} ${GENERAL:+--general "$GENERAL"} --out "$DATA"
    [ -n "${PLAIN:-}" ] && [ -n "${GENERAL:-}" ] || echo "WARNING: PLAIN or GENERAL not set: sft.jsonl lacks that replay (PRD 6.4 Stage 1)" >&2
    "$PY" - "$DATA/run.json" "$ROWS" "$ENGINE_COMMIT" "$(git rev-parse HEAD)" "$STEPS" <<'EOF'
import json, sys, time
out, rows, engine, repo, steps = sys.argv[1:]
json.dump({"rows": rows, "engine_commit": engine, "repo_commit": repo, "steps": int(steps),
           "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(out, "w"), indent=1)
EOF
    echo "data -> $DATA (not uploaded; the sft and grpo jobs mount it read-only)"
    ;;

  plain)
    # The chosen base model writes the plain football answers with the engine's best option as a hint (PRD §6.4
    # Stage 1), on stock vLLM (offline LLM.chat, thinking off). The job filters them (plain_answers.py filter),
    # prints the summary and the kept rows (gzip+base64) into its log, and pushes them to a private repo with
    # hub_sync (upload, list, size and SHA-256 check, seal). Small files only; no weights.
    [ -f "$REPLAY/plain_prompts.jsonl" ] || { echo "no $REPLAY/plain_prompts.jsonl: run make_replay.py first" >&2; exit 1; }
    N_PROMPTS=$(wc -l < "$REPLAY/plain_prompts.jsonl" | tr -d ' ')
    PLAIN_TIMEOUT=${PLAIN_TIMEOUT:-40m}
    LLM_KW=${PLAIN_LLM_KWARGS:-'{"moe_backend": "triton", "gpu_memory_utilization": 0.9}'}
    echo "estimate $CAND plain: $N_PROMPTS prompts x <= 160 tokens; model download + ~4.5 min vLLM start + ~2-4 min" \
      "generation; job ~15 min ~ \$$(calc "15 / 60 * $PRICE_H200"); timeout $PLAIN_TIMEOUT caps it at" \
      "\$$(calc "${PLAIN_TIMEOUT%m} / 60 * $PRICE_H200"). Output repo $PLAIN_REPO"
    [ "$MODE" = --detach ] && snapshot plain
    JOBIN=$REPLAY/_plain_job  # mount only the two small inputs, never the downloaded dataset next to them
    mkdir -p "$JOBIN" && cp "$REPLAY/plain_prompts.jsonl" "$REPLAY/manifest.json" "$JOBIN/"
    run_job "fin-plain-$CAND" --flavor h200 --timeout "$PLAIN_TIMEOUT" --secrets HF_TOKEN --label "final=$ENG8-plain" \
      -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -v "$CODE/halo_sport:/src/halo_sport:ro" -v "$JOBIN:/replay:ro" -v "$BUCKET:/outputs" \
      "$VLLM_IMAGE" -- bash -lc "set -euo pipefail
        test -f /src/halo_sport/jobs/plain_answers.py || { echo 'halo_sport not mounted at /src/halo_sport' >&2; exit 97; }
        test -f /replay/plain_prompts.jsonl || { echo 'replay dir not mounted at /replay' >&2; exit 97; }
        R=/tmp/plain; mkdir -p \$R/out $OUT/plain; cd /src
        python3 -m halo_sport.jobs.hub_sync preflight --repo $PLAIN_REPO $FORCE_FLAG
        cp /replay/manifest.json \$R/out/replay_manifest.json
        sha256sum /replay/plain_prompts.jsonl | tee \$R/out/plain_prompts.sha256
        python3 -m halo_sport.jobs.plain_answers generate --model $MODEL --prompts /replay/plain_prompts.jsonl \
          --out \$R/out/raw_answers.jsonl --llm-kwargs '$LLM_KW'
        python3 -m halo_sport.jobs.plain_answers filter --prompts /replay/plain_prompts.jsonl \
          --answers \$R/out/raw_answers.jsonl --model $MODEL --out \$R/out/plain_answers_$CAND.jsonl --summary \$R/out/summary.json
        echo PLAIN_SUMMARY_BEGIN; cat \$R/out/summary.json; echo PLAIN_SUMMARY_END
        head -5 \$R/out/plain_answers_$CAND.jsonl
        echo PLAIN_ROWS_B64_BEGIN; gzip -c \$R/out/plain_answers_$CAND.jsonl | base64 -w 0; echo; echo PLAIN_ROWS_B64_END
        cp \$R/out/summary.json \$R/out/plain_answers_$CAND.jsonl $OUT/plain/ || true
        python3 -m halo_sport.jobs.hub_sync push --repo $PLAIN_REPO --dir \$R/out
        python3 -m halo_sport.jobs.hub_sync seal --repo $PLAIN_REPO --meta stage=plain --meta candidate=$CAND \
          --meta engine_commit=$ENGINE_COMMIT --meta base=$MODEL --out \$R/verified.json
        sync"
    if [ "$MODE" = --detach ]; then
      check_jobs "$JOB_ID"
      echo "after it ends: ENGINE_COMMIT=$ENGINE_COMMIT $0 plain-fetch $CAND   (writes $REPLAY/plain_answers_$CAND.jsonl)"
    else
      echo "dry run: nothing submitted. SUBMIT=1 ENGINE_COMMIT=$ENGINE_COMMIT $0 plain $CAND submits 1x h200." >&2
    fi
    ;;

  plain-fetch)
    # Laptop: check the sealed plain repo, download the kept rows into $REPLAY, print the filter summary.
    PYTHONPATH=. "$HUBPY" -m halo_sport.jobs.hub_sync verify --repo "$PLAIN_REPO" --require-sealed \
      --expect "plain_answers_$CAND.jsonl" summary.json _verified.json
    "$HF" download "$PLAIN_REPO" "plain_answers_$CAND.jsonl" summary.json --local-dir "$REPLAY/plain_$CAND"
    cp "$REPLAY/plain_$CAND/plain_answers_$CAND.jsonl" "$REPLAY/plain_answers_$CAND.jsonl"
    cat "$REPLAY/plain_$CAND/summary.json"
    echo "next: PLAIN=$REPLAY/plain_answers_$CAND.jsonl GENERAL=$REPLAY/general.jsonl ROWS=... STEPS=... DATA=... $0 data"
    ;;

  general)
    # SFT v3 on-policy general replay (general_onpolicy.py): the BASE model answers the selected single-turn
    # UltraChat prompts, thinking off, T = 0, max 1,536 tokens, through the Gate 2 render (evaluate.user_ids) and
    # `vllm serve` on stock vLLM. Raw answers go into the job log (gzip+base64) and the bucket; the CPU filter runs
    # on the laptop (general_onpolicy.py filter). No weights are written.
    ONPOL=${ONPOL:-$REPLAY/onpolicy_v3}
    GEN_NAME=${GEN_NAME:-prompts}  # a top-up batch: GEN_NAME=prompts_b (general_onpolicy.py prompts --name prompts_b --skip ...)
    [ -f "$ONPOL/$GEN_NAME.jsonl" ] || { echo "no $ONPOL/$GEN_NAME.jsonl: run general_onpolicy.py prompts first" >&2; exit 1; }
    N_PROMPTS=$(wc -l < "$ONPOL/$GEN_NAME.jsonl" | tr -d ' ')
    GEN_TIMEOUT=${GEN_TIMEOUT:-45m}
    echo "estimate $CAND general: $N_PROMPTS prompts x <= 1536 tokens; model download + ~4.5 min vLLM start + ~5-10 min" \
      "generation; job ~20 min ~ \$$(calc "20 / 60 * $PRICE_H200"); timeout $GEN_TIMEOUT caps it at" \
      "\$$(calc "${GEN_TIMEOUT%m} / 60 * $PRICE_H200")"
    [ "$MODE" = --detach ] && snapshot general
    JOBIN=$ONPOL/_job  # only the prompts, never the downloaded dataset
    mkdir -p "$JOBIN" && cp "$ONPOL/$GEN_NAME.jsonl" "$ONPOL/prompts_manifest.json" "$JOBIN/"
    run_job "fin-general-$CAND" --flavor h200 --timeout "$GEN_TIMEOUT" --secrets HF_TOKEN --label "final=$ENG8-general" \
      -e HF_HOME=/tmp/hf -v "$CODE/halo_sport:/src/halo_sport:ro" -v "$JOBIN:/onpol:ro" -v "$BUCKET:/outputs" \
      "$VLLM_IMAGE" -- bash -lc "set -euo pipefail
        test -f /src/halo_sport/jobs/general_onpolicy.py || { echo 'halo_sport not mounted at /src/halo_sport' >&2; exit 97; }
        test -f /onpol/$GEN_NAME.jsonl || { echo 'prompts not mounted at /onpol' >&2; exit 97; }
        R=/tmp/gen; mkdir -p \$R $OUT/general; cd /src; sha256sum /onpol/$GEN_NAME.jsonl
        python3 -m halo_sport.jobs.general_onpolicy generate --prompts /onpol/$GEN_NAME.jsonl --model $MODEL --out \$R/raw.jsonl
        echo GEN_RAW_B64_BEGIN; gzip -c \$R/raw.jsonl | base64 -w 0; echo; echo GEN_RAW_B64_END
        cp \$R/raw.jsonl $OUT/general/raw_${CAND}_$GEN_NAME.jsonl || true
        hf buckets cp \$R/raw.jsonl $BUCKET/final/$ENG8/$CAND/general/raw_${CAND}_$GEN_NAME.jsonl || true
        sync; sleep 30"
    if [ "$MODE" = --detach ]; then
      check_jobs "$JOB_ID"
      echo "after it ends: decode GEN_RAW_B64 from the log into $ONPOL/raw_$GEN_NAME.jsonl, then general_onpolicy.py filter"
    else
      echo "dry run: nothing submitted. SUBMIT=1 ENGINE_COMMIT=$ENGINE_COMMIT $0 general $CAND submits 1x h200." >&2
    fi
    ;;

  sft)
    need_data
    SFT_ROWS=$("$PY" -c "import json; m=json.load(open('$DATA/final_manifest.json')); print(m.get('sft_rows_total', m['sft_rows']))")  # football + replay rows
    SFT_STEPS=$(( EPOCHS * ((SFT_ROWS + ROWS_PER_SFT_STEP - 1) / ROWS_PER_SFT_STEP) ))
    TRAIN_MIN=$(minutes "$SFT_STEPS * $SFT_S / 60")
    SFT_TIMEOUT=${SFT_TIMEOUT:-$(minutes "$TRAIN_MIN * 1.3 + 45")m}  # + model load, merge, ~50-70 GB upload
    echo "estimate $CAND sft: $SFT_ROWS rows ~ $SFT_STEPS steps x ${SFT_S} s = ${TRAIN_MIN} min training;" \
      "job ~$(( TRAIN_MIN + 30 )) min ~ \$$(calc "($TRAIN_MIN + 30) / 60 * $PRICE_H200"); timeout $SFT_TIMEOUT" \
      "caps it at \$$(calc "${SFT_TIMEOUT%m} / 60 * $PRICE_H200")"
    INIT_CMD=true; MODEL_FLAG=; JOIN_CMD=true; SKIP_MORE=
    if [ -n "$INIT_SFT_REPO" ]; then
      [ -n "$INIT_SFT_REV" ] || { echo "INIT_SFT_REPO needs INIT_SFT_REV (a sealed revision)" >&2; exit 2; }
      "$HUBPY" -c "
from huggingface_hub import HfApi
api = HfApi()
c = [x for x in api.list_repo_commits('$INIT_SFT_REPO') if x.commit_id.startswith('$INIT_SFT_REV')]
assert c and c[0].title.startswith('verified:'), 'INIT_SFT_REV is not a sealed (verified:) commit of $INIT_SFT_REPO'
print('continuation from', '$INIT_SFT_REPO', c[0].commit_id)" || exit 1
      INIT_CMD="python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$INIT_SFT_REPO', '_verified.json', revision='$INIT_SFT_REV'))); a=m['adapter']; s('$INIT_SFT_REPO', revision='$INIT_SFT_REV', local_dir='/tmp/run/init-repo', allow_patterns=[a + '/*']); open('/tmp/run/init_path','w').write('/tmp/run/init-repo/' + a)\"
        INIT=\$(cat /tmp/run/init_path); test -f \$INIT/adapter_model.safetensors || { echo 'init adapter not downloaded' >&2; exit 1; }
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$INIT --output_dir /tmp/run/init-merged --device_map auto
        test -f /tmp/run/init-merged/config.json || { echo 'merge of base + init adapter failed' >&2; exit 1; }
        python -c \"from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('/tmp/run/init-merged'); print('tokenizer', len(t))\""
      MODEL_FLAG=--model_name_or_path=/tmp/run/init-merged
      # The trainer's README names the local merged dir as base_model, which the Hub refuses (Dec 9): leave it out.
      SKIP_MORE=,README.md
      JOIN_CMD="python -m halo_sport.jobs.hub_sync push --repo $SFT_REPO --dir \$ADAPTER --path-in-repo delta-adapter
        python -m halo_sport.join_adapters --first \$INIT --second \$ADAPTER --out /tmp/run/joined
        rm -rf /tmp/run/init-merged; ADAPTER=/tmp/run/joined"
      echo "continuation: start adapter $INIT_SFT_REPO@$INIT_SFT_REV, merged into the base before training; +~8 min"
    fi
    [ "$MODE" = --detach ] && snapshot sft
    run_job "fin-sft-$CAND" --flavor h200 --timeout "$SFT_TIMEOUT" --secrets HF_TOKEN \
      --label "final=$ENG8-sft" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf \
      -e ENGINE_COMMIT="$ENGINE_COMMIT" -e HUB_SYNC_SKIP="tokenizer.json,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin$SKIP_MORE" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$CODE/jinja-templates:/workspace/jinja-templates:ro" -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /workspace/jinja-templates/gemma4/gemma4-sft-thinking-off.jinja || { echo 'jinja-templates not mounted' >&2; exit 97; }
        test -f /data/sft.jsonl && test -f /data/final_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
        R=/tmp/run; mkdir -p \$R/meta $OUT; cp /data/final_manifest.json /data/run.json \$R/meta/; cp \$R/meta/* $OUT/
        python -m halo_sport.jobs.hub_sync preflight --repo $SFT_REPO $FORCE_FLAG
        $PREP
        $INIT_CMD
        date +%s > $OUT/sft_start; df -h /tmp
        python -m halo_sport.jobs.hub_sync watch --repo $SFT_REPO --dir \$R/sft --stop-file \$R/train_done --prefix checkpoints &
        W=\$!
        RC=0; halo launch sft $SFT_CFG --output_dir=\$R/sft --num_train_epochs=$EPOCHS $MODEL_FLAG || RC=\$?
        touch \$R/train_done; WRC=0; wait \$W || WRC=\$?
        [ \$RC = 0 ] || { echo \"SFT failed (exit \$RC); pushed checkpoints are in $SFT_REPO/checkpoints\" >&2; exit \$RC; }
        ADAPTER=\$(ls -d \$R/sft/checkpoint-* | sort -V | tail -1)
        python -m halo_sport.jobs.hub_sync summary --trainer-state \$ADAPTER/trainer_state.json
        cp \$ADAPTER/trainer_state.json $OUT/trainer_state.json || true
        $JOIN_CMD
        # Adapter only: the account's private storage cannot hold a ~52 GB merged model (Dec 8: commit refused).
        # Every consumer merges base + adapter on its own disk (GRPO trainer; the server gets it by the first sync).
        python -m halo_sport.jobs.hub_sync push --repo $SFT_REPO --dir \$ADAPTER --path-in-repo sft-adapter
        python -m halo_sport.jobs.hub_sync push --repo $SFT_REPO --dir \$R/meta --path-in-repo meta
        [ \$WRC = 0 ] || echo 'WARNING: a mid-run checkpoint push failed; the final adapter is in sft-adapter/' >&2
        python -m halo_sport.jobs.hub_sync seal --repo $SFT_REPO --meta stage=sft --meta candidate=$CAND \
          --meta engine_commit=$ENGINE_COMMIT --meta base=$MODEL --meta adapter=sft-adapter --meta merged=none ${INIT_SFT_REPO:+--meta init=$INIT_SFT_REPO@$INIT_SFT_REV} --out \$R/verified.json
        cp \$R/verified.json $OUT/sft_verified.json; date +%s > $OUT/sft_end; sync; sleep 30"
    if [ "$MODE" = --detach ]; then
      check_jobs "$JOB_ID"
      echo "after it ends: DATA=$DATA ENGINE_COMMIT=$ENGINE_COMMIT $0 verify $CAND"
    else
      echo "dry run: nothing submitted. SUBMIT=1 DATA=$DATA ENGINE_COMMIT=$ENGINE_COMMIT $0 sft $CAND submits 1x h200." >&2
    fi
    ;;

  grpo)
    need_data
    STEPS=${STEPS:?set STEPS to the GRPO phase 1 steps}
    POOL=$(manifest_get pool_size)
    MAKE_STEPS=$(manifest_get steps)
    [ "$STEPS" -le "$MAKE_STEPS" ] || { echo "STEPS=$STEPS exceeds the $MAKE_STEPS steps the pool ($POOL rows) was sized for: more than 2 passes" >&2; exit 1; }
    # The merged SFT model: the sealed revision of the SFT repo.
    SFT_REV=$("$HUBPY" -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
try:
    if not api.file_exists('$SFT_REPO', '_verified.json'):
        sys.exit(3)
    print(api.model_info('$SFT_REPO').sha)
except Exception as e:
    print(e, file=sys.stderr); sys.exit(4)
" 2>/dev/null) || SFT_REV=
    if [ -z "$SFT_REV" ]; then
      [ "$MODE" = --detach ] && { echo "$SFT_REPO is missing or not sealed (_verified.json): run sft first, then verify" >&2; exit 1; }
      echo "WARNING (dry run): $SFT_REPO is missing or not sealed; the spec uses revision main" >&2
      SFT_REV=main
    fi
    GRPO_S=${GRPO_STEP_S:-$GRPO_S}  # GRPO_STEP_S: a measured step time (smoke, Dec 9: 64 rows ~ 41.5 s at G 16; the arms at G 8 measured 65 s)
    TRAIN_MIN=$(minutes "$STEPS * $GRPO_S / 60")
    GRPO_TIMEOUT=${GRPO_TIMEOUT:-$(minutes "$TRAIN_MIN * 1.3 + 40")m}  # + SFT download, vLLM start, final push
    SERVER_TIMEOUT=$(( ${GRPO_TIMEOUT%m} + 15 ))m
    echo "estimate $CAND grpo: $STEPS steps x ${GRPO_S} s = ${TRAIN_MIN} min training; 2 jobs ~$(( TRAIN_MIN + 25 )) min each" \
      "~ \$$(calc "2 * ($TRAIN_MIN + 25) / 60 * $PRICE_H200"); timeouts $GRPO_TIMEOUT + $SERVER_TIMEOUT cap it at" \
      "\$$(calc "(${GRPO_TIMEOUT%m} + ${SERVER_TIMEOUT%m}) / 60 * $PRICE_H200"). Pool $POOL rows, config $GRPO_CFG."
    echo "SFT model: $SFT_REPO@$SFT_REV -> GRPO adapter repo $GRPO_REPO"
    [ "$MODE" = --detach ] && snapshot grpo
    GROUP="fin-grpo-$CAND$ARM_SFX-$(date +%m%d%H%M%S)"  # unique: a reused group name routes the trainer to an older server
    run_job "fin-vllm-$CAND$ARM_SFX" --flavor h200 --timeout "$SERVER_TIMEOUT" --label "final=$ENG8-grpo" \
      --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 -e HF_HOME=/tmp/hf --secrets HF_TOKEN \
      -v "$CODE/jinja-templates:/jinja-templates:ro" \
      "$VLLM_IMAGE" -- vllm serve "$MODEL" "${RL_FLAGS[@]}" "${SERVE[@]}"  # base; the trainer's forced train-begin sync pushes the merged SFT weights before the first rollout
    SERVER_ID=$JOB_ID
    run_job "fin-grpo-$CAND$ARM_SFX" --flavor h200 --timeout "$GRPO_TIMEOUT" --label "final=$ENG8-grpo" --network-group "$GROUP" \
      --secrets HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf \
      -e DIST_NCCL_TIMEOUT_MINUTES=60 -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -e HUB_SYNC_SKIP="tokenizer.json,tokenizer_config.json,chat_template.jinja,processor_config.json,README.md,optimizer.pt,scheduler.pt,rng_state*.pth,training_args.bin" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$CODE/jinja-templates:/workspace/jinja-templates:ro" \
      -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /data/grpo.jsonl && test -f /data/final_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
        R=/tmp/run; mkdir -p \$R $OUT/grpo${GRPO_TAG:-}$ARM_SFX; cp /data/final_manifest.json /data/run.json $OUT/grpo${GRPO_TAG:-}$ARM_SFX/
        CFG=$GRPO_CFG
        if [ $ARM = choice ]; then CFG=\$R/grpo_phase1_${CAND}_choice_only.yaml; cp $GRPO_CFG \$CFG;
          printf 'environment_kwargs:\\n  choice_only: true\\n' >> \$CFG; fi
        grep -n 'choice_only\|^seed' \$CFG || true
        python -m halo_sport.jobs.hub_sync preflight --repo $GRPO_REPO $FORCE_FLAG
        $PREP
        python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; print(s('$SFT_REPO', revision='$SFT_REV', local_dir='/tmp/run/sft-repo', allow_patterns=[a + '/*'])); open('/tmp/run/adapter_path','w').write('/tmp/run/sft-repo/' + a)\"
        ADAPTER=\$(cat \$R/adapter_path); test -f \$ADAPTER/adapter_model.safetensors || { echo 'sealed SFT adapter not downloaded' >&2; exit 1; }
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$ADAPTER --output_dir \$R/sft-merged --device_map auto
        test -f \$R/sft-merged/config.json || { echo 'merge of base + SFT adapter failed' >&2; exit 1; }
        # The adapter dir carries no tokenizer.json (hub_sync skips it), so the merge saved a 5-token tokenizer:
        # write the base tokenizer over it, as the server's (the engine preflight compares their renders).
        python -c \"from transformers import AutoTokenizer as T; t=T.from_pretrained('$MODEL'); t.save_pretrained('\$R/sft-merged'); print('tokenizer', len(t))\"
        du -sh \$R/sft-merged
        python -m halo_sport.jobs.hub_sync watch --repo $GRPO_REPO --dir \$R/grpo --stop-file \$R/train_done --prefix '' &
        W=\$!
        RC=0
        torchrun --nproc_per_node=1 halo_sport/jobs/train_env_grpo.py \$CFG \
          --model_name_or_path=\$R/sft-merged --model_name=$MODEL --max_steps=$STEPS --output_dir=\$R/grpo \
          --rollout_server_url=http://\${HF_NETWORK_GROUP_PREFIX}vllm:8000 || RC=\$?
        touch \$R/train_done; WRC=0; wait \$W || WRC=\$?
        LAST=\$(ls -d \$R/grpo/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
        for C in \$R/grpo/checkpoint-*; do [ -d \$C ] && cp -r \$C $OUT/grpo${GRPO_TAG:-}$ARM_SFX/ || true; done  # bucket copy: private storage is limited
        [ -n \"\$LAST\" ] && python -m halo_sport.jobs.hub_sync summary --trainer-state \$LAST/trainer_state.json && cp \$LAST/trainer_state.json $OUT/grpo${GRPO_TAG:-}$ARM_SFX/ || true
        python -m halo_sport.jobs.hub_sync push --repo $GRPO_REPO --dir \$R/grpo
        python -m halo_sport.jobs.hub_sync seal --repo $GRPO_REPO --meta stage=grpo1 --meta candidate=$CAND \
          --meta engine_commit=$ENGINE_COMMIT --meta sft_repo=$SFT_REPO --meta sft_revision=$SFT_REV \
          --meta steps=$STEPS --meta arm=$ARM --meta pool_sha256=$(shasum -a 256 "$DATA/grpo.jsonl" | cut -c1-64) --meta trainer_exit=\$RC --out \$R/verified.json
        cp \$R/verified.json $OUT/grpo${GRPO_TAG:-}$ARM_SFX/grpo_verified.json; sync
        [ \$WRC = 0 ] || echo 'WARNING: a checkpoint push during training failed; the final push above covers it' >&2
        exit \$RC"
    TRAINER_ID=$JOB_ID
    if [ "$MODE" = --detach ]; then
      echo "server $SERVER_ID trainer $TRAINER_ID (network group $GROUP)"
      echo "STOP THE SERVER when the trainer ends: $HF jobs cancel $SERVER_ID   (its --timeout $SERVER_TIMEOUT caps the cost)"
      echo "  trainer state: $HF jobs inspect $TRAINER_ID"
      check_jobs "$SERVER_ID" "$TRAINER_ID" || true
      echo "STOP THE SERVER when the trainer ends: $HF jobs cancel $SERVER_ID"
      echo "then: DATA=$DATA ENGINE_COMMIT=$ENGINE_COMMIT STEPS=$STEPS $0 verify $CAND"
    else
      echo "after a real submit, stop the server when the trainer ends: $HF jobs cancel <fin-vllm-$CAND job id>" >&2
      echo "dry run: nothing submitted. SUBMIT=1 DATA=$DATA ENGINE_COMMIT=$ENGINE_COMMIT STEPS=$STEPS $0 grpo $CAND submits 2x h200." >&2
    fi
    ;;

  gate2)
    # Gate 2 (PRD §8): ONE job serves base and then the sealed SFT model, one after the other, on a stock vLLM
    # 0.32.0 in its own venv (the Gate 1d `run` stage install and serve flags), weights on the container disk only.
    # Inputs: `python -m halo_sport.jobs.gate2 inputs` (development rows, 200 general + 50 plain leakage prompts the
    # SFT never saw, MMLU 500, IFEval 541). The job log is the primary result channel (G2_SUMMARY_BEGIN/END; the raw
    # completions as tar+gzip+base64 between G2_RAW_B64_BEGIN/END); then /outputs and an explicit `hf buckets cp`.
    G2_INPUTS=${G2_INPUTS:-/Users/admin/Projects/white/data/dev/$ENG8/gate2-v4}  # gate2/ holds the old system prompt
    for f in dev_rows.jsonl leak_general.jsonl leak_plain.jsonl mmlu.jsonl ifeval.jsonl manifest.json; do
      [ -f "$G2_INPUTS/$f" ] || { echo "no $G2_INPUTS/$f: run python -m halo_sport.jobs.gate2 inputs first" >&2; exit 1; }
    done
    "$PY" -c "
from halo_sport.evaluate import load_decisions
rows = load_decisions('$G2_INPUTS/dev_rows.jsonl')  # refuses held-out and non-development matches
print(f'gate2 inputs: {len(rows)} development rows from', sorted({r[\"match\"] for r in rows}))
"
    # The sealed revision: the commit that wrote _verified.json (hub_sync seal).
    SFT_REV=$("$HUBPY" -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
try:
    sealed = [c for c in api.list_repo_commits('$SFT_REPO') if c.title.startswith('verified:')]
    if not sealed or not api.file_exists('$SFT_REPO', '_verified.json', revision=sealed[0].commit_id):
        sys.exit(3)
    print(sealed[0].commit_id)
except Exception as e:
    print(e, file=sys.stderr); sys.exit(4)
" 2>/dev/null) || SFT_REV=
    if [ -z "$SFT_REV" ]; then
      [ "$MODE" = --detach ] && { echo "$SFT_REPO is missing or not sealed (_verified.json): Gate 2 refused" >&2; exit 1; }
      echo "WARNING (dry run): $SFT_REPO is missing or not sealed; the spec uses revision main. SUBMIT=1 refuses." >&2
      SFT_REV=main
    fi
    G2_TIMEOUT=${G2_TIMEOUT:-60m}
    # G2_ARGS: extra gate2 run flags, e.g. --base-raw /gate2/base_raw (reuse an earlier Gate 2's base answers).
    # $G2_INPUTS/spike/manifest.json: after Gate 2, the same merged model samples spike.py sets (SPIKE_PLAN).
    G2_ARGS=${G2_ARGS:-}
    SPIKE_PLAN=${SPIKE_PLAN:-}
    [ -f "$G2_INPUTS/spike/manifest.json" ] && { [ -n "$SPIKE_PLAN" ] || { echo "set SPIKE_PLAN for $G2_INPUTS/spike" >&2; exit 2; }; echo "after Gate 2: spike sets $SPIKE_PLAN"; }
    echo "estimate $CAND gate2: base download ~3 min + adapter merge ~4 min (vLLM install in parallel); per model" \
      "~4.5 min vLLM start + ~5 min answers (500 dev, 250 leakage, 500 MMLU, 541 IFEval); job ~30-38 min ~" \
      "\$$(calc "38 / 60 * $PRICE_H200"); timeout $G2_TIMEOUT caps it at \$$(calc "${G2_TIMEOUT%m} / 60 * $PRICE_H200")"
    echo "SFT model: $SFT_REPO@$SFT_REV; base $MODEL; inputs $G2_INPUTS"
    [ "$MODE" = --detach ] && snapshot gate2
    R=/tmp/run
    run_job "fin-gate2-$CAND" --flavor h200 --timeout "$G2_TIMEOUT" --secrets HF_TOKEN --label "final=$ENG8-gate2" \
      -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$G2_INPUTS:/gate2:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/jobs/gate2.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /gate2/dev_rows.jsonl || { echo 'gate2 inputs not mounted at /gate2' >&2; exit 97; }
        mkdir -p $R $OUT/gate2; cp /gate2/manifest.json $OUT/gate2/inputs_manifest.json; date +%s > $OUT/gate2/start; df -h /tmp
        ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 \
          && { uv pip install -q --python /tmp/vllm/bin/python --no-deps lm-eval==0.4.9 \
               && uv pip install -q --python /tmp/vllm/bin/python langdetect immutabledict nltk packaging \
               || echo 'IFEval checker install FAILED: IFEval NOT RUN'; } ) > /tmp/vllm_install.log 2>&1 &
        VLLM_PID=\$!
        # Adapter-only SFT repo (cfdcd0c2): read _verified.json at the sealed revision, download only its adapter,
        # merge base + adapter on the container disk. No weights are pushed anywhere (private storage is full).
        python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); print('SEALED', json.dumps(m)); a=m['adapter']; print(s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*'])); open('$R/adapter_path','w').write('$R/sft-repo/' + a)\"
        ADAPTER=\$(cat $R/adapter_path); test -f \$ADAPTER/adapter_model.safetensors || { echo 'sealed SFT adapter not downloaded: Gate 2 refused' >&2; exit 1; }
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$ADAPTER --output_dir $R/sft-merged --device_map auto
        test -f $R/sft-merged/config.json || { echo 'merge of base + SFT adapter failed' >&2; exit 1; }
        du -sh $R/sft-merged; df -h /tmp
        wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
        tail -3 /tmp/vllm_install.log
        mkdir -p /tmp/g2_src && cp -r /workspace/halo_sport /tmp/g2_src/  # outside /workspace: no halo package
        cd /tmp/g2_src
        PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/g2_src /tmp/vllm/bin/python -c 'from halo_sport.jobs import gate2; gate2.load_ifeval_checker(); print(\"IFEval checker OK\")' || true
        RC=0
        PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/g2_src /tmp/vllm/bin/python -m halo_sport.jobs.gate2 run --inputs /gate2 \
          --base $MODEL --tokenizer $MODEL --sft $R/sft-merged --sft-repo $SFT_REPO --sft-revision $SFT_REV \
          --serve-args '--moe-backend triton --max-model-len 4096' --out $R/g2 $G2_ARGS || RC=\$?
        if [ -f /gate2/spike/manifest.json ]; then
          SRC=0
          PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/g2_src /tmp/vllm/bin/python -m halo_sport.jobs.spike run --inputs /gate2/spike \
            --model $R/sft-merged --tokenizer $MODEL --out $R/sp --plan '$SPIKE_PLAN' || SRC=\$?
          echo SPIKE_RC \$SRC
          echo SPIKE_RAW_B64_BEGIN; tar czf - -C $R sp | base64 -w 0; echo; echo SPIKE_RAW_B64_END
          tar czf $R/sp_raw.tgz -C $R sp && hf buckets cp $R/sp_raw.tgz $BUCKET/final/$ENG8/$CAND/gate2/sp_raw.tgz || true
        fi
        if [ -d $R/g2 ]; then
          echo G2_RAW_B64_BEGIN; tar czf - -C $R g2 | base64 -w 0; echo; echo G2_RAW_B64_END
          tar czf $R/g2_raw.tgz -C $R g2
          cp $R/g2/gate2_summary.json $OUT/gate2/ 2>/dev/null || true
          for f in g2/gate2_summary.json g2_raw.tgz; do
            [ -f $R/\$f ] && hf buckets cp $R/\$f $BUCKET/final/$ENG8/$CAND/gate2/\$(basename \$f) || true
          done
        fi
        date +%s > $OUT/gate2/end; sync; sleep 60
        exit \$RC"
    if [ "$MODE" = --detach ]; then
      check_jobs "$JOB_ID"
      echo "result: $HF jobs logs $JOB_ID | sed -n '/^G2_SUMMARY_BEGIN/,/^G2_SUMMARY_END/p'"
    else
      echo "dry run: nothing submitted. SUBMIT=1 DATA=$DATA ENGINE_COMMIT=$ENGINE_COMMIT $0 gate2 $CAND submits 1x h200." >&2
    fi
    ;;

  evalfinal)
    # Final phase 1 evaluation (plan Step 5, reply_002): ONE job. It merges the sealed SFT adapter once; the SFT
    # model runs the spike suite (its Gate 2 ran before); each sealed GRPO arm (ARMS, GRPO_TAG, checkpoint-$STEPS) is
    # merged on top of the SFT model into its own dir (the container disk has ~27 TB) and runs Gate 2 (all base
    # answers reused) and the spike suite. Inputs: EVAL_INPUTS/gate2 (gate2-v4 + base_raw/), EVAL_INPUTS/spike.
    EVAL_INPUTS=${EVAL_INPUTS:?set EVAL_INPUTS to the dir with gate2/ and spike/}
    # ARMS: arm or arm@step entries (phase 2 trajectory: "full@60 full@120 full@135 choice@135"); a bare arm takes
    # checkpoint-$STEPS. SKIP_SFT_SPIKE=1: the SFT model's spike suite ran before on the same inputs.
    ARMS=${ARMS:-full choice}
    case " $ARMS " in *" full "*|*" choice "*) STEPS=${STEPS:?set STEPS to the GRPO steps (the final checkpoint)} ;; esac
    for f in gate2/dev_rows.jsonl gate2/base_raw/dev.jsonl spike/manifest.json; do
      [ -f "$EVAL_INPUTS/$f" ] || { echo "no $EVAL_INPUTS/$f" >&2; exit 1; }
    done
    "$PY" -c "
import json
from halo_sport.evaluate import load_decisions
from halo_sport.reward import SYSTEM_PROMPT
rows = load_decisions('$EVAL_INPUTS/gate2/dev_rows.jsonl')
assert all(r['system'] == SYSTEM_PROMPT for r in rows), 'dev rows with another system prompt'
print('eval inputs:', len(rows), 'development rows; spike sets', json.load(open('$EVAL_INPUTS/spike/manifest.json'))['sets'])"
    sealed_rev() { "$HUBPY" -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
s = [c for c in api.list_repo_commits('$1') if c.title.startswith('verified:')]
if not s or not api.file_exists('$1', '_verified.json', revision=s[0].commit_id):
    sys.exit(3)
print(s[0].commit_id)" 2>/dev/null; }
    SFT_REV=$(sealed_rev "$SFT_REPO") || SFT_REV=
    [ -n "$SFT_REV" ] || { [ "$MODE" = --detach ] && { echo "$SFT_REPO not sealed" >&2; exit 1; }; SFT_REV=main; }
    ARM_LIST=
    for E in $ARMS; do
      A=${E%%@*}; S=${STEPS:-}; L=$A
      case "$E" in *@*) S=${E#*@}; L=$A-$S ;; esac
      case "$A" in full) SX= ;; choice) SX=-choice ;; *) echo "arm $A: full or choice" >&2; exit 2 ;; esac
      REPO=$NS/halo-final-$CAND-grpo1${GRPO_TAG:-}$SX-$ENG8
      REV=$(sealed_rev "$REPO") || REV=
      if [ -z "$REV" ]; then
        [ "$MODE" = --detach ] && { echo "$REPO not sealed: run the arm first" >&2; exit 1; }
        echo "WARNING (dry run): $REPO not sealed; the spec uses main" >&2; REV=main
      fi
      echo "arm $L: $REPO@$REV checkpoint-$S"
      ARM_LIST="$ARM_LIST $L:$REPO:$REV:$S"
    done
    EVAL_TIMEOUT=${EVAL_TIMEOUT:-66m}
    echo "estimate $CAND evalfinal: setup ~8 min; SFT spike ~10 min; per arm ~4 min merge + ~7 min Gate 2 + ~10 min spike;" \
      "timeout $EVAL_TIMEOUT caps it at \$$(calc "${EVAL_TIMEOUT%m} / 60 * $PRICE_H200")"
    echo "SFT model: $SFT_REPO@$SFT_REV"
    [ "$MODE" = --detach ] && snapshot evalfinal${EVAL_SUFFIX:+-$EVAL_SUFFIX}  # EVAL_SUFFIX: parallel jobs, own bucket file
    R=/tmp/run
    PYV="PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/g2_src /tmp/vllm/bin/python"
    run_job "fin-eval-$CAND${EVAL_SUFFIX:+-$EVAL_SUFFIX}" --flavor h200 --timeout "$EVAL_TIMEOUT" --secrets HF_TOKEN --label "final=$ENG8-eval" \
      -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$EVAL_INPUTS:/ev:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -uo pipefail
        test -f /workspace/halo_sport/jobs/gate2.py || { echo 'halo_sport not mounted' >&2; exit 97; }
        test -f /ev/gate2/dev_rows.jsonl || { echo 'eval inputs not mounted at /ev' >&2; exit 97; }
        mkdir -p $R/out; df -h /tmp
        ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 \
          && { uv pip install -q --python /tmp/vllm/bin/python --no-deps lm-eval==0.4.9 \
               && uv pip install -q --python /tmp/vllm/bin/python langdetect immutabledict nltk packaging \
               || echo 'IFEval checker install FAILED'; } ) > /tmp/vllm_install.log 2>&1 &
        VLLM_PID=\$!
        python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/adapter_path','w').write('$R/sft-repo/' + a)\" || exit 1
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$(cat $R/adapter_path) --output_dir $R/sft-merged --device_map auto || exit 1
        test -f $R/sft-merged/config.json || { echo 'SFT merge failed' >&2; exit 1; }
        wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
        mkdir -p /tmp/g2_src && cp -r /workspace/halo_sport /tmp/g2_src/
        save() { tar czf $R/eval_raw.tgz -C $R out && hf buckets cp $R/eval_raw.tgz $BUCKET/final/$ENG8/$CAND/evalfinal${GRPO_TAG:+-$GRPO_TAG}${EVAL_SUFFIX:+-$EVAL_SUFFIX}/eval_raw.tgz || true; }
        WS=\$PWD
        cd /tmp/g2_src
        if [ -z "${SKIP_SFT_SPIKE:-}" ]; then
          $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $R/sft-merged --tokenizer $MODEL --out $R/out/sft/sp; echo EVAL_RC sft spike \$?
          save
        fi
        for X in $ARM_LIST; do
          A=\${X%%:*}; REST=\${X#*:}; REPO=\${REST%%:*}; REST=\${REST#*:}; REV=\${REST%%:*}; S=\${REST##*:}
          python -c \"from huggingface_hub import snapshot_download as s; print(s('\$REPO', revision='\$REV', local_dir='$R/grpo-\$A', allow_patterns=['checkpoint-\$S/*']))\" || { echo EVAL_RC \$A download 1; continue; }
          AD=$R/grpo-\$A/checkpoint-\$S
          grep -o '\"base_model_name_or_path\": *\"[^\"]*\"' \$AD/adapter_config.json
          ( cd \$WS && python scripts/after_training/merge_peft_adapters.py --adapter_dir \$AD --output_dir $R/m-\$A --device_map auto ); echo EVAL_RC \$A merge \$?
          test -f $R/m-\$A/config.json || continue
          $PYV -m halo_sport.jobs.gate2 run --inputs /ev/gate2 --base $MODEL --tokenizer $MODEL --sft $R/m-\$A --sft-repo \$REPO \
            --sft-revision \$REV --serve-args '--moe-backend triton --max-model-len 4096' --out $R/out/\$A/g2 --base-raw /ev/gate2/base_raw; echo EVAL_RC \$A gate2 \$?
          $PYV -m halo_sport.jobs.spike run --inputs /ev/spike --model $R/m-\$A --tokenizer $MODEL --out $R/out/\$A/sp; echo EVAL_RC \$A spike \$?
          save
        done
        echo EVAL_RAW_B64_BEGIN; tar czf - -C $R out | base64 -w 0; echo; echo EVAL_RAW_B64_END
        save; sync; sleep 30"
    if [ "$MODE" = --detach ]; then check_jobs "$JOB_ID"; else
      echo "dry run: nothing submitted. SUBMIT=1 ... $0 evalfinal $CAND submits 1x h200." >&2; fi
    ;;

  verify)
    RC=0
    echo "== SFT $SFT_REPO: expected merged model (config.json, model*.safetensors), sft-adapter/, meta/, checkpoints/, _verified.json"
    PYTHONPATH=. "$HUBPY" -m halo_sport.jobs.hub_sync verify --repo "$SFT_REPO" --require-sealed --expect \
      config.json 'model*.safetensors' sft-adapter/adapter_model.safetensors sft-adapter/adapter_config.json \
      meta/final_manifest.json 'checkpoints/checkpoint-*/adapter_model.safetensors' _verified.json || RC=1
    GEXP=('checkpoint-*/adapter_model.safetensors' _verified.json)
    [ -n "${STEPS:-}" ] && GEXP+=("checkpoint-$STEPS/adapter_model.safetensors")
    echo "== GRPO $GRPO_REPO: expected checkpoint-*/ (every 25 steps), ${STEPS:+checkpoint-$STEPS/, }_verified.json"
    PYTHONPATH=. "$HUBPY" -m halo_sport.jobs.hub_sync verify --repo "$GRPO_REPO" --require-sealed --expect "${GEXP[@]}" || RC=1
    echo "== small files in the bucket: $BUCKET/final/$ENG8/$CAND"
    "$HF" buckets ls "${BUCKET#hf://buckets/}/final/$ENG8/$CAND" -R 2>&1 || true
    exit $RC
    ;;
  *) echo "unknown stage $STAGE (data, plain, plain-fetch, sft, gate2, grpo, evalfinal, verify)" >&2; exit 2 ;;
esac
