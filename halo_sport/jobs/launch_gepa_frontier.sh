#!/usr/bin/env bash
# "Prompting cannot do it" suite (halo_sport/jobs/gepa_frontier.py) on Hugging Face Jobs: at most 2 x 1x H200, one
# persistent vLLM 0.32.0 server each (the launch_final_eval.sh install), Base Gemma 4 only. Post-hoc internal baseline
# experiment; NOT submission.yaml's eval_command.
#
#   GF=<dir>                         launch_gepa_frontier.sh gepa      # job 1: GEPA on development M1 (no sealed data)
#   GF=<dir> FINAL=1 HALO_FINAL_EVAL=1 launch_gepa_frontier.sh sealed  # job 2: sealed M1 + M3 base prompting
#   GF=<dir> JOB=<id> KIND=gepa|sealed launch_gepa_frontier.sh fetch    # decode the raw tarball from the job log
#
# DRY RUN BY DEFAULT; SUBMIT=1 submits. Timeouts cap the spend: job 1 30 min ($2.50), job 2 40 min ($3.33).
set -euo pipefail
STAGE=${1:?stage: gepa, sealed or fetch}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
MODEL=google/gemma-4-26B-A4B-it
IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
GF=${GF:-/Users/admin/Projects/white/data/gepa_frontier}
LEDGER=$GF/ledger.jsonl
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
cd "$(git rev-parse --show-toplevel)"

case "$STAGE" in
  gepa|sealed)
    if [ "$STAGE" = gepa ]; then
      IN=$GF/inputs; TIMEOUT=${GF_TIMEOUT:-30m}; BUDGET=${GF_BUDGET_S:-900}; FLAG=
      [ -f "$IN/manifest.json" ] || { echo "no $IN/manifest.json" >&2; exit 1; }
    else
      [ "${FINAL:-0}" = 1 ] && [ "${HALO_FINAL_EVAL:-}" = 1 ] || { echo "sealed needs FINAL=1 and HALO_FINAL_EVAL=1" >&2; exit 2; }
      IN=$GF/sealed_inputs; TIMEOUT=${GF_TIMEOUT:-40m}; BUDGET=${GF_BUDGET_S:-1800}; FLAG=--final-sealed-run
      [ -f "$IN/manifest.json" ] || { echo "no $IN/manifest.json" >&2; exit 1; }
    fi
    JOBNAME=gepaf-$STAGE
    TAG=$(tr a-z A-Z <<< "$STAGE")
    OUT=/outputs/gepa_frontier/$STAGE
    CODE=.
    if [ "$MODE" = --detach ]; then
      SNAP=$GF/_code/$JOBNAME-$(date +%Y%m%d%H%M%S); mkdir -p "$SNAP/code" && rsync -a ./halo_sport/ "$SNAP/code/halo_sport/" && CODE=$SNAP/code
    fi
    R=/tmp/run
    run_out=$("$HF" jobs run "$MODE" --name "$JOBNAME" --flavor h200 --timeout "$TIMEOUT" --secrets HF_TOKEN \
      --label "gepaf=$STAGE" -e HF_HOME=/tmp/hf -e HALO_FINAL_EVAL="${HALO_FINAL_EVAL:-0}" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$IN:/inputs:ro" -v "$BUCKET:/outputs" \
      "$IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/jobs/gepa_frontier.py || { echo 'halo_sport not mounted' >&2; exit 97; }
        mkdir -p $R/raw $OUT; date +%s > $OUT/start; echo GEPAF_STAGE $STAGE start \$(date +%T)
        uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 > /tmp/vllm_install.log 2>&1 \
          || { tail -30 /tmp/vllm_install.log; exit 1; }
        echo SETUP_DONE \$(date +%T)
        ( while sleep 60; do mkdir -p $OUT/raw; cp -r $R/raw/. $OUT/raw/ 2>/dev/null || true; done ) &
        mkdir -p /tmp/src && cp -r /workspace/halo_sport /tmp/src/ && cd /tmp/src
        RC=0
        PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/src /tmp/vllm/bin/python -m halo_sport.jobs.gepa_frontier $STAGE \
          --inputs /inputs --model $MODEL --tokenizer $MODEL --out $R/raw --budget-s $BUDGET $FLAG || RC=\$?
        pkill -f 'vllm serve' || true
        echo GEPAF_${TAG}_RAW_B64_BEGIN; tar czf - -C $R raw | base64 -w 0; echo; echo GEPAF_${TAG}_RAW_B64_END
        mkdir -p $OUT/raw; cp -r $R/raw/. $OUT/raw/ || true
        tar czf $R/raw.tgz -C $R raw; hf buckets cp $R/raw.tgz $BUCKET/gepa_frontier/$STAGE/raw.tgz || true
        echo JOB_RC \$RC; date +%s > $OUT/end; sync; sleep 10
        exit \$RC")
    echo "$run_out"
    if [ "$MODE" = --detach ]; then
      id=$(grep -oE '[0-9a-f]{24}' <<< "$run_out" | head -1)
      printf '{"run": "%s", "job_id": "%s", "flavor": "h200", "timeout": "%s", "submitted": "%s"}\n' \
        "$JOBNAME" "$id" "$TIMEOUT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LEDGER"
      echo "JOB $JOBNAME $id https://huggingface.co/jobs/$NS/$id"
    else
      echo "dry run: nothing submitted (SUBMIT=1 submits 1x h200, timeout $TIMEOUT)." >&2
    fi
    ;;
  fetch)
    JOB=${JOB:?set JOB}; KIND=${KIND:?gepa or sealed}; TAG=$(tr a-z A-Z <<< "$KIND")
    DEST=$GF/$KIND; mkdir -p "$DEST"
    "$HF" jobs logs "$JOB" > "$DEST/job.log"
    sed -n "/^GEPAF_${TAG}_RAW_B64_BEGIN/,/^GEPAF_${TAG}_RAW_B64_END/p" "$DEST/job.log" | sed '1d;$d' | base64 -d | tar xzf - -C "$DEST"
    echo "raw -> $DEST/raw"; ls -la "$DEST/raw" | head -40
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
