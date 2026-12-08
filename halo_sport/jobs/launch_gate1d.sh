#!/usr/bin/env bash
# Gate 1d fast model probe on Hugging Face Jobs (PRD §6.4 Stage 0, §8 Gate 1d): a short LoRA SFT on 1,500 corpus
# rows, then 150 probe decisions x G = 16 answers on vLLM, graded with halo_sport/reward.py. Candidates: gemma4 qwen36.
#
#   CORPUS=<dir or rows.jsonl, local or hf://buckets/...> ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh split
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh sft   [gemma4 qwen36]  # 1 epoch LoRA SFT + merge (1x H200 each)
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh probe [gemma4 qwen36]  # after sft ends: vLLM probe (1x H200 each)
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh run   [gemma4 qwen36]  # ONE job per model: sft, merge, probe
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh choose                 # CPU: fetch both summaries, apply the rule
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh watch sft|probe|run [cands] [--once] [--no-retry]  # hf_watch.py
#   ENGINE_COMMIT=<sha> halo_sport/jobs/launch_gate1d.sh retry g1d-sft-gemma4-r1  # that one job again, same spec
#
# SUBMIT=1 sft/probe snapshot halo_sport/ and jinja-templates/ into $DATA/_launch/<stage>/code, mount the snapshot,
# record the stage (run.env) and start `watch` in the background (nohup, log $DATA/_launch/<stage>/watch.log). The
# watcher resubmits a job killed by infrastructure through `retry`, at most twice, never one that failed in code.
# retry reuses the snapshot, image, volumes, env and timeout; for sft it sets FORCE=1, so the retry replaces the
# failed attempt's own outputs under $BUCKET/gate1d/<engine 8>/<cand>/ and nothing else.
#
# `run` (use this one): the bucket mount drops large and late writes when the container exits (Dec 8: the adapter and
# the merged weights of the sft stage never arrived), so `run` keeps every weight on the container disk (/tmp/run):
# SFT, merge, then the probe on a stock vLLM 0.32.0 installed into its own venv (uv) while SFT trains, because the
# training image has no vLLM. Only small files reach /outputs: run.json, split_manifest.json, trainer_state.json, the
# probe's summary.json and completions.jsonl, and run_end last. No weights are kept.
#
# `split` runs on this machine (CPU): halo_sport/jobs/gate1d_split.py refuses any non-calibration match and any corpus
# whose manifest names another engine commit, and writes sft.jsonl, probe.jsonl, split_manifest.json (row hashes)
# and run.json (engine commit, repo commit, corpus path) into $DATA. Every job copies the last two into its outputs.
# DRY RUN BY DEFAULT: `hf jobs run --dry-run` prints the job spec, submits nothing and costs nothing. SUBMIT=1 submits.
# With no candidate, a stage submits both, detached, so they run in parallel. Outputs: $BUCKET/gate1d/<engine 8>/<cand>/.
set -euo pipefail

STAGE=${1:?stage: split, sft, probe, choose, watch or retry}
shift
CANDS=()
WATCH_ARGS=()
for a in "$@"; do
  if [[ "$a" == --* ]]; then WATCH_ARGS+=("$a"); else CANDS+=("$a"); fi
done
if [ "$STAGE" = watch ]; then
  WSTAGE=${CANDS[0]:?watch sft|probe|run [candidates]}
  CANDS=("${CANDS[@]:1}")
fi
[ "$STAGE" != retry ] && [ ${#CANDS[@]} -eq 0 ] && CANDS=(gemma4 qwen36)
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
ENGINE_COMMIT=${ENGINE_COMMIT:?set ENGINE_COMMIT to the engine commit the corpus was generated at}
RUN_TAG=${RUN_TAG:-}  # optional: a second run on one engine commit, e.g. optB -> data and outputs under bb2bd150-optB
export RUN_TAG
RUN_ID=${ENGINE_COMMIT:0:8}${RUN_TAG:+-$RUN_TAG}
DATA=${GATE1D_DATA:-$HOME/Projects/white/data/gate1d/$RUN_ID}
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"
SELF=$(pwd)/halo_sport/jobs/launch_gate1d.sh
CODE=.  # holds halo_sport/ and jinja-templates/; the stage's snapshot on SUBMIT=1 and on retry

need_split() {
  [ -f "$DATA/split_manifest.json" ] || { echo "no $DATA/split_manifest.json: run the split stage first" >&2; exit 1; }
}

model_of() {
  case "$1" in
    gemma4) echo google/gemma-4-26B-A4B-it ;;
    qwen36) echo Qwen/Qwen3.6-35B-A3B ;;
    *) echo "unknown candidate $1" >&2; exit 2 ;;
  esac
}

# SUBMIT=1: freeze the code this stage's jobs (and their retries) mount, and record the stage for watch and retry.
snapshot_stage() {
  local st=$1 dir=$DATA/_launch/$1
  mkdir -p "$dir/code"
  rsync -a --delete ./halo_sport/ "$dir/code/halo_sport/"
  rsync -a --delete ./jinja-templates/ "$dir/code/jinja-templates/"
  printf '%s\n' "REPO_COMMIT=$(git rev-parse HEAD)" "ENGINE_COMMIT=$ENGINE_COMMIT" "RUN_TAG=$RUN_TAG" "CANDS=(${CANDS[*]})" \
    "SUBMITTED_AT=$(date -u -v-10M +%Y-%m-%dT%H:%M:%S)" > "$dir/run.env"
  CODE=$dir/code
}

# One job: stage sft or probe for one candidate, under the given name. Label gate1d=<engine 8>-<stage>.
submit_one() {
  local st=$1 CAND=$2 name=$3 force=${4:-${FORCE:-0}} MODEL OUT PREP
  MODEL=$(model_of "$CAND")
  OUT=/outputs/gate1d/$RUN_ID/$CAND
  if [ "$st" = sft ]; then
    # Qwen3.6: tilelang for the gated delta rule's backward, then the image's own torch/triton/NVIDIA wheels back
    # (NCCL 2.31.2), exactly as Gate 1c's fix 8533a636.
    PREP=true
    [ "$CAND" = qwen36 ] && PREP="pip list --format=freeze | grep -E '^(torch|triton|nvidia-)' > /tmp/pin.txt && pip install -q tilelang && pip install -q --no-deps -r /tmp/pin.txt && python -c 'import torch; print(\"NCCL\", torch.cuda.nccl.version())'"
    "$HF" jobs run "$MODE" --name "$name" --flavor h200 --timeout 60m --secrets HF_TOKEN \
      --label "gate1d=$RUN_ID-sft" \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /data/split_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
        if [ -e $OUT/sft_start ] && [ '$force' != 1 ]; then echo '$OUT already holds a run (FORCE=1 replaces it)' >&2; exit 1; fi
        rm -rf $OUT/sft $OUT/sft-merged $OUT/sft_end $OUT/probe
        mkdir -p $OUT && cp /data/split_manifest.json /data/run.json $OUT/
        $PREP
        date +%s > $OUT/sft_start
        halo launch sft halo_sport/jobs/sft_gate1d_$CAND.yaml --output_dir=$OUT/sft
        ADAPTER=\$(ls -d $OUT/sft/checkpoint-* | sort -V | tail -1)
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$ADAPTER\" --output_dir $OUT/sft-merged --device_map auto
        date +%s > $OUT/sft_end"
  elif [ "$st" = run ]; then
    PREP=true
    [ "$CAND" = qwen36 ] && PREP="pip list --format=freeze | grep -E '^(torch|triton|nvidia-)' > /tmp/pin.txt && pip install -q tilelang && pip install -q --no-deps -r /tmp/pin.txt && python -c 'import torch; print(\"NCCL\", torch.cuda.nccl.version())'"
    local R=/tmp/run
    "$HF" jobs run "$MODE" --name "$name" --flavor h200 --timeout 90m --secrets HF_TOKEN \
      --label "gate1d=$RUN_ID-run" \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$CODE/jinja-templates:/workspace/probe-templates/jinja-templates:ro" \
      -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/__init__.py || { echo 'halo_sport not mounted at /workspace/halo_sport' >&2; exit 97; }
        test -f /data/split_manifest.json || { echo 'data not mounted at /data' >&2; exit 97; }
        if [ -e $OUT/run_start ] && [ '$force' != 1 ]; then echo '$OUT already holds a run (FORCE=1 replaces it)' >&2; exit 1; fi
        rm -rf $OUT/probe $OUT/run_end $OUT/sft_end
        mkdir -p $OUT/probe $R && cp /data/split_manifest.json /data/run.json $OUT/
        date +%s > $OUT/run_start; df -h /tmp
        ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 ) > /tmp/vllm_install.log 2>&1 &
        VLLM_PID=\$!
        $PREP
        halo launch sft halo_sport/jobs/sft_gate1d_$CAND.yaml --output_dir=$R/sft
        ADAPTER=\$(ls -d $R/sft/checkpoint-* | sort -V | tail -1)
        cp \"\$ADAPTER/trainer_state.json\" $OUT/trainer_state.json || true
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$ADAPTER\" --output_dir $R/merged --device_map auto
        date +%s > $OUT/merge_end; du -sh $R/merged; df -h /tmp
        wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
        mkdir -p /tmp/probe_src && cp -r /workspace/halo_sport /tmp/probe_src/  # outside /workspace: no halo package
        cd /tmp/probe_src && PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/probe_src /tmp/vllm/bin/python -m halo_sport.probe_models run \
          --model $R/merged --tokenizer $MODEL --candidate $CAND --questions /data/probe.jsonl \
          --template-root /workspace/probe-templates --serve-args '--moe-backend triton --max-model-len 4096' --out $R/probe
        # Late writes to the mount can be lost at exit: the results also go to the job log (the summary as JSON, the
        # completions as gzip+base64 between markers), then an explicit bucket copy, then a wait for the mount to flush.
        echo G1D_SUMMARY_BEGIN; cat $R/probe/summary.json; echo G1D_SUMMARY_END
        echo G1D_COMPLETIONS_B64_BEGIN; gzip -c $R/probe/completions.jsonl | base64 -w 0; echo; echo G1D_COMPLETIONS_B64_END
        cp $R/probe/summary.json $R/probe/completions.jsonl $OUT/probe/
        for f in summary.json completions.jsonl; do hf buckets cp $R/probe/\$f $BUCKET/gate1d/$RUN_ID/$CAND/probe/\$f || true; done
        date +%s > $OUT/run_end; sync; sleep 120"
  else
    "$HF" jobs run "$MODE" --name "$name" --flavor h200 --timeout 45m --secrets HF_TOKEN \
      --label "gate1d=$RUN_ID-probe" \
      -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" -e PYTHONPATH=/src \
      -v "$CODE/halo_sport:/src/halo_sport:ro" -v "$CODE/jinja-templates:/src/jinja-templates:ro" \
      -v "$DATA:/data:ro" -v "$BUCKET:/outputs" \
      "$VLLM_IMAGE" -- bash -lc "set -euo pipefail
        test -f /src/halo_sport/__init__.py || { echo 'halo_sport not mounted at /src/halo_sport' >&2; exit 97; }
        test -f /data/probe.jsonl || { echo 'data not mounted at /data' >&2; exit 97; }
        test -f $OUT/sft_end || { echo 'no merged SFT model yet: $OUT/sft_end missing' >&2; exit 1; }
        cd /src && python3 -m halo_sport.probe_models run --model $OUT/sft-merged --tokenizer $MODEL \
          --candidate $CAND --questions /data/probe.jsonl --template-root /src \
          --serve-args '--moe-backend triton --max-model-len 4096' --out $OUT/probe
        cp /data/split_manifest.json /data/run.json $OUT/probe/"
  fi
}

# Submit one stage for every candidate; on SUBMIT=1 start its watcher in the background.
submit_stage() {
  local st=$1
  need_split
  for CAND in "${CANDS[@]}"; do model_of "$CAND" > /dev/null; done
  [ "$MODE" = --detach ] && snapshot_stage "$st"
  for CAND in "${CANDS[@]}"; do
    submit_one "$st" "$CAND" "g1d-$st-$CAND"
  done
  if [ "$MODE" = --detach ]; then
    local log=$DATA/_launch/$st/watch.log
    ENGINE_COMMIT=$ENGINE_COMMIT GATE1D_DATA=$DATA SUBMIT=1 nohup "$SELF" watch "$st" "${CANDS[@]}" > "$log" 2>&1 &
    echo "watcher: PID $! log $log status $DATA/_launch/$st/watch_status.json" >&2
  else
    echo "dry run: nothing submitted. SUBMIT=1 $0 $st submits ${#CANDS[@]} x h200 jobs." >&2
  fi
}

case "$STAGE" in
  split)
    CORPUS=${CORPUS:?set CORPUS to the corpus dir or rows.jsonl (local path or hf://buckets/...)}
    mkdir -p "$DATA/corpus"
    ROWS=$CORPUS
    if [[ "$CORPUS" == hf://* ]]; then
      SRC=${CORPUS%/rows.jsonl}
      "$HF" buckets cp "$SRC/rows.jsonl" "$DATA/corpus/rows.jsonl"
      "$HF" buckets cp "$SRC/manifest.json" "$DATA/corpus/manifest.json"
      ROWS=$DATA/corpus/rows.jsonl
    elif [ -d "$CORPUS" ]; then
      ROWS=$CORPUS/rows.jsonl
    fi
    # PROBE_FIXED=<probe.jsonl> PROBE_SOURCE=<its corpus rows.jsonl>: keep that probe, SFT = every disjoint row.
    FIXED=()
    [ -n "${PROBE_FIXED:-}" ] && FIXED=(--probe-fixed "$PROBE_FIXED" --probe-source-rows "${PROBE_SOURCE:?set PROBE_SOURCE}")
    "$PY" -m halo_sport.jobs.gate1d_split --rows "$ROWS" --engine-commit "$ENGINE_COMMIT" --out "$DATA" ${FIXED[@]+"${FIXED[@]}"}
    "$PY" - "$DATA/run.json" "$CORPUS" "$ENGINE_COMMIT" "$(git rev-parse HEAD)" "$(git status --porcelain -- halo_sport | shasum -a 256 | cut -c1-16)" <<'EOF'
import json, sys, time
out, corpus, engine, repo, dirty = sys.argv[1:]
json.dump({"corpus": corpus, "engine_commit": engine, "repo_commit": repo, "halo_sport_dirty_hash": dirty,
           "split_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, open(out, "w"), indent=1)
EOF
    echo "data -> $DATA"
    ;;
  sft) submit_stage sft ;;
  probe) submit_stage probe ;;
  run) submit_stage run ;;
  retry)
    NAME=${CANDS[0]:?retry <job name>, e.g. g1d-sft-gemma4-r1}
    BASE=$NAME
    while [[ "$BASE" =~ ^(.+)-(r[0-9]+|retry(-?[0-9]+)?)$ ]]; do BASE=${BASH_REMATCH[1]}; done
    [[ "$BASE" =~ ^g1d-(sft|probe|run)-([a-z0-9]+)$ ]] || { echo "$NAME is not a Gate 1d sft, probe or run job" >&2; exit 2; }
    ST=${BASH_REMATCH[1]}
    CAND=${BASH_REMATCH[2]}
    [ -f "$DATA/_launch/$ST/run.env" ] || { echo "no $DATA/_launch/$ST/run.env: $ST was not submitted with SUBMIT=1" >&2; exit 1; }
    CODE=$DATA/_launch/$ST/code
    [ -f "$CODE/halo_sport/__init__.py" ] || { echo "no snapshot at $CODE" >&2; exit 1; }
    need_split
    submit_one "$ST" "$CAND" "$NAME" 1  # FORCE=1: replace the failed attempt's own outputs
    ;;
  watch)
    [[ "$WSTAGE" =~ ^(sft|probe|run)$ ]] || { echo "watch sft|probe|run [candidates]" >&2; exit 2; }
    ENV=$DATA/_launch/$WSTAGE/run.env
    SINCE=()
    if [ -f "$ENV" ]; then
      # shellcheck disable=SC1090
      source "$ENV"
      SINCE=(--since "$SUBMITTED_AT")
    fi
    if [ "${SUBMIT:-0}" != 1 ] && [[ " ${WATCH_ARGS[*]-} " != *" --no-retry "* ]]; then
      echo "watch without SUBMIT=1 is read only (--no-retry)" >&2
      WATCH_ARGS+=(--no-retry)
    fi
    mkdir -p "$DATA/_launch/$WSTAGE"
    NAMES=()
    for CAND in "${CANDS[@]}"; do NAMES+=("g1d-$WSTAGE-$CAND"); done
    export ENGINE_COMMIT GATE1D_DATA=$DATA SUBMIT=${SUBMIT:-0}
    exec "$PY" -m halo_sport.jobs.hf_watch --hf "$HF" --namespace "$NS" --label "gate1d=$RUN_ID-$WSTAGE" \
      --expect "${NAMES[@]}" --retry-cmd "$SELF retry" --status-file "$DATA/_launch/$WSTAGE/watch_status.json" \
      ${SINCE[@]+"${SINCE[@]}"} ${WATCH_ARGS[@]+"${WATCH_ARGS[@]}"}
    ;;
  choose)
    mkdir -p "$DATA/results"
    for CAND in "${CANDS[@]}"; do
      "$HF" buckets cp "$BUCKET/gate1d/$RUN_ID/$CAND/probe/summary.json" "$DATA/results/$CAND.summary.json"
    done
    "$PY" -m halo_sport.probe_models choose "$DATA"/results/*.summary.json
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
