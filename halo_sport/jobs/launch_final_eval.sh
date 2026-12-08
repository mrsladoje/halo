#!/usr/bin/env bash
# The single final frozen evaluation (PRD §5.3 invariant 6, §6.5; analysis_plan P1-P4) on Hugging Face Jobs:
# one 1x H200 job per model (base with the factored prompt, the SFT-only checkpoint, GRPO full arm, GRPO choice-only
# arm). Each job samples every item set with seeds 42, 43, 44 (halo_sport/jobs/final_eval.py run), scores it, prints
# the summary between FINAL_EVAL_<NAME>_BEGIN/END and the raw completions (tar+gzip+base64) between
# FINAL_EVAL_<NAME>_RAW_B64_BEGIN/END, then copies the small files to the bucket with an explicit `hf buckets cp`.
#
#   MATCHES=development SEED_M1=7177       launch_final_eval.sh prepare      # CPU, this machine: build the inputs
#   INPUTS=<dir>                           launch_final_eval.sh plan         # CPU: item counts, token bound, cost
#   INPUTS=<dir> ENGINE_COMMIT=<sha>       launch_final_eval.sh run <base|sft|grpo_full|grpo_choice|all>
#   INPUTS=<dir> JOB=<id> NAME=<name>      launch_final_eval.sh fetch        # laptop: decode the log, score again
#
# DRY RUN BY DEFAULT: `hf jobs run --dry-run` prints the job spec and submits nothing. SUBMIT=1 submits.
#
# THE SEAL. The held-out matches are read only by the single final frozen evaluation run: `prepare` with
# MATCHES=held_out, and `run`/`plan` on inputs that name a held-out match, need FINAL=1 (passes --final-sealed-run)
# AND HALO_FINAL_EVAL=1 exported in your shell (forwarded to the job). Anything else refuses before any file is read.
#
# Weights: no merged model exists on the Hub and private storage is full (cfdcd0c2). Each job downloads the sealed
# adapters only, merges base + SFT adapter on the container disk (scripts/after_training/merge_peft_adapters.py,
# TRAIN image), then for a GRPO arm merges its adapter on top of that merged SFT model, and serves the result with a
# stock vLLM 0.32.0 venv (the Gate 2 install). Nothing is pushed.
set -euo pipefail

STAGE=${1:?stage: prepare, plan, run or fetch}
WHO=${2:-}
HF=${HF:-/Users/admin/.venvs/hfjobs/bin/hf}
PY=${PY:-/Users/admin/.venvs/halo-movement/bin/python}
SKPY=${SKPY:-/Users/admin/.venvs/xt-offline/bin/python}  # has scikit-learn (the specialist)
HUBPY=${HUBPY:-$(dirname "$HF")/python}
NS=${HF_NAMESPACE:-mrsladoje}
BUCKET="hf://buckets/$NS/halo-runs"
CAND=gemma4
MODEL=google/gemma-4-26B-A4B-it
TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
PRICE_H200=5.00
MATCHES=${MATCHES:-development}
ENGINE8=bb2bd150
SFT_REPO=${SFT_REPO:-$NS/halo-final-$CAND-sft-$ENGINE8}
GRPO_FULL_REPO=${GRPO_FULL_REPO:-$NS/halo-final-$CAND-grpo1-$ENGINE8}
GRPO_CHOICE_REPO=${GRPO_CHOICE_REPO:-$NS/halo-final-$CAND-grpo1-choice-$ENGINE8}
INPUTS=${INPUTS:-/Users/admin/Projects/white/data/final_eval/$MATCHES-${SEED_M1:-x}}
MODE=--dry-run
[ "${SUBMIT:-0}" = 1 ] && MODE=--detach
SEALED_FLAG=
if [ "${FINAL:-0}" = 1 ]; then
  [ "${HALO_FINAL_EVAL:-}" = 1 ] || { echo "FINAL=1 needs HALO_FINAL_EVAL=1 exported too (the seal)" >&2; exit 2; }
  SEALED_FLAG=--final-sealed-run
fi
cd "$(git rev-parse --show-toplevel)"
CODE=.
calc() { "$PY" -c "print(round($1, 2))"; }

case "$STAGE" in
  prepare)
    # CPU. M1 decisions (every layout) + M2 real passes, P3 pairs, SportD M3/M4, M6, the specialist's scores.
    SEED_M1=${SEED_M1:?set SEED_M1 (held-out: the unseen M1 seed committed before GRPO; development: e.g. 7177)}
    MOMENTS=${MOMENTS:-4000}  # x2 with mirrors; ~13% of jobs survive g_min, class and the 50/50 cap (development)
    WORKERS=${WORKERS:-14}
    WORK=${WORK:-$INPUTS/../_work-$(basename "$INPUTS")}
    mkdir -p "$INPUTS" "$WORK"
    "$PY" -m halo_sport.eval.m1m2 build --matches "$MATCHES" $SEALED_FLAG --seed "$SEED_M1" --moments "$MOMENTS" \
      --workers "$WORKERS" --out "$WORK/m1m2"
    "$PY" -m halo_sport.eval.faithfulness pairs --labelled "$WORK/m1m2/_m1_labelled" --matches "$MATCHES" $SEALED_FLAG \
      --n 100 --max-bases "${P3_BASES:-900}" --workers "$WORKERS" --out "$WORK/p3"
    "$PY" -I -c "import sys; sys.path.insert(0, '$PWD'); from halo_sport.eval.sportd import main; main(['build', '--out', '$WORK/sportd'])"
    "$PY" -m halo_sport.eval.general build --cache "${M6_CACHE:-/Users/admin/Projects/white/data/eval/m6cache}" \
      --out "$WORK/general/items.jsonl" $( [ -f /Users/admin/Projects/white/data/replay/general.jsonl ] && echo --exclude /Users/admin/Projects/white/data/replay/general.jsonl )
    "$SKPY" -m halo_sport.eval.specialist fit --rows /Users/admin/Projects/white/data/corpus/corpus-bb2bd150/optionB/rows.jsonl \
      --out "$WORK/specialist.pkl"
    "$SKPY" -m halo_sport.eval.specialist score --model "$WORK/specialist.pkl" --m1 "$WORK/m1m2/m1.jsonl" \
      --m2 "$WORK/m1m2/m2.jsonl" --matches "$MATCHES" $SEALED_FLAG --out "$WORK/specialist_summary.json" > /dev/null
    # The mounted inputs: item files only (no labelling logs).
    mkdir -p "$INPUTS/p3" "$INPUTS/sportd" "$INPUTS/general"
    cp "$WORK"/m1m2/{m1,m1_layout,m1_plain,m2}.jsonl "$WORK/m1m2/build_manifest.json" "$INPUTS/"
    cp "$WORK"/p3/{pairs,p3_base,p3_twin}.jsonl "$WORK/p3/pairs_manifest.json" "$INPUTS/p3/"
    cp "$WORK"/sportd/{m3,m4,m3_subset,m4_subset}.jsonl "$WORK/sportd/frontier_subset_200.json" "$WORK/sportd/build_manifest.json" "$INPUTS/sportd/"
    cp "$WORK/general/items.jsonl" "$INPUTS/general/"
    "$PY" - "$INPUTS" "$MATCHES" "$SEED_M1" "$(git rev-parse HEAD)" <<'EOF'
import hashlib, json, sys, time
from pathlib import Path
from halo_sport.eval.sealed import parse_matches
inputs, matches, seed, commit = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
files = {str(p.relative_to(inputs)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(inputs.rglob("*")) if p.is_file() and p.name != "inputs_manifest.json"}
man = {"matches": list(parse_matches(matches)), "m1_seed": seed, "repo_commit": commit, "engine": "bb2bd150",
       "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sha256": files}
(inputs / "inputs_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1), len(files), "files")
EOF
    echo "inputs -> $INPUTS (work files in $WORK; the specialist summary is $WORK/specialist_summary.json)"
    ;;

  plan)
    "$PY" -m halo_sport.jobs.final_eval plan --inputs "$INPUTS" $SEALED_FLAG
    ;;

  run)
    [ -f "$INPUTS/inputs_manifest.json" ] || { echo "no $INPUTS/inputs_manifest.json: run prepare first" >&2; exit 1; }
    "$PY" -m halo_sport.jobs.final_eval plan --inputs "$INPUTS" $SEALED_FLAG > /dev/null  # the seal, before any job
    ENGINE_COMMIT=${ENGINE_COMMIT:?set ENGINE_COMMIT}
    case "$WHO" in
      all) for n in base sft grpo_full grpo_choice; do "$0" run "$n"; done; exit 0 ;;
      base|sft|grpo_full|grpo_choice) ;;
      *) echo "run: base, sft, grpo_full, grpo_choice or all" >&2; exit 2 ;;
    esac
    sealed_rev() {  # the commit that wrote _verified.json (hub_sync seal); empty when none
      "$HUBPY" -c "
from huggingface_hub import HfApi
api = HfApi()
c = [c for c in api.list_repo_commits('$1') if c.title.startswith('verified:')]
print(c[0].commit_id if c and api.file_exists('$1', '_verified.json', revision=c[0].commit_id) else '')
" 2>/dev/null || true
    }
    SFT_REV=$(sealed_rev "$SFT_REPO")
    GRPO_REPO=; GRPO_REV=
    case "$WHO" in grpo_full) GRPO_REPO=$GRPO_FULL_REPO ;; grpo_choice) GRPO_REPO=$GRPO_CHOICE_REPO ;; esac
    [ -n "$GRPO_REPO" ] && GRPO_REV=$(sealed_rev "$GRPO_REPO")
    for pair in "sft:$SFT_REV" ${GRPO_REPO:+"grpo:$GRPO_REV"}; do
      if [ "$WHO" != base ] && [ -z "${pair#*:}" ]; then
        [ "$MODE" = --detach ] && { echo "${pair%%:*} repo not sealed (_verified.json): refused" >&2; exit 1; }
        echo "WARNING (dry run): ${pair%%:*} repo not sealed; the spec uses revision main. SUBMIT=1 refuses." >&2
      fi
    done
    SFT_REV=${SFT_REV:-main}; GRPO_REV=${GRPO_REV:-main}
    TIMEOUT=${FE_TIMEOUT:-150m}
    echo "estimate $WHO: setup (download, merge(s), vLLM install in parallel) ~10-20 min + vLLM start ~5 min +" \
      "sampling ~45-90 min (about 31,000 answers: 3 seeds of ~10,400 items, plus <= 200 trace edits) + scoring ~3 min;" \
      "job ~1.2-1.9 h ~ \$$(calc "1.2 * $PRICE_H200")-\$$(calc "1.9 * $PRICE_H200"); timeout $TIMEOUT caps it at" \
      "\$$(calc "${TIMEOUT%m} / 60 * $PRICE_H200")"
    if [ "$MODE" = --detach ]; then
      SNAP=$INPUTS/../_launch-final-eval-$WHO-$(date +%Y%m%d%H%M%S)
      mkdir -p "$SNAP/code" && rsync -a ./halo_sport/ "$SNAP/code/halo_sport/" && CODE=$SNAP/code
    fi
    R=/tmp/run
    OUT=/outputs/final/$ENGINE8/$CAND/final_eval/$WHO
    TAG=$(tr a-z A-Z <<< "$WHO")
    # model setup inside the job: base = the hub base model; sft = base + SFT adapter; grpo = (base + SFT) + GRPO adapter
    SETUP="echo base model; echo $MODEL > $R/model_path"
    if [ "$WHO" != base ]; then
      SETUP="python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); print('SEALED SFT', json.dumps(m)); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/sft_adapter','w').write('$R/sft-repo/' + a)\"
        test -f \$(cat $R/sft_adapter)/adapter_model.safetensors || { echo 'sealed SFT adapter missing' >&2; exit 1; }
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$(cat $R/sft_adapter) --output_dir $R/sft-merged --device_map auto
        test -f $R/sft-merged/config.json || { echo 'SFT merge failed' >&2; exit 1; }
        echo $R/sft-merged > $R/model_path"
    fi
    if [ -n "$GRPO_REPO" ]; then
      # The GRPO adapter is the final output dir at the repo root (checkpoint-<steps>/ as the fallback); its
      # adapter_config names the trainer's merged SFT path, which is replaced by this job's merged SFT dir.
      SETUP="$SETUP
        python -c \"
import json, os
from huggingface_hub import hf_hub_download as d, snapshot_download as s
m = json.load(open(d('$GRPO_REPO', '_verified.json', revision='$GRPO_REV'))); print('SEALED GRPO', json.dumps(m))
root = s('$GRPO_REPO', revision='$GRPO_REV', local_dir='$R/grpo-repo', allow_patterns=['adapter_*', 'checkpoint-%s/adapter_*' % m.get('steps', 'x')])
a = m.get('adapter') or ('' if os.path.exists(os.path.join(root, 'adapter_model.safetensors')) else 'checkpoint-%s' % m.get('steps'))
ad = os.path.join(root, a); cfg = os.path.join(ad, 'adapter_config.json'); c = json.load(open(cfg))
print('GRPO adapter', ad, 'trained on', c.get('base_model_name_or_path')); c['base_model_name_or_path'] = '$R/sft-merged'
json.dump(c, open(cfg, 'w'), indent=1); open('$R/grpo_adapter', 'w').write(ad)\"
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$(cat $R/grpo_adapter) --output_dir $R/grpo-merged --device_map auto
        test -f $R/grpo-merged/config.json || { echo 'GRPO merge failed' >&2; exit 1; }
        rm -rf $R/sft-merged; echo $R/grpo-merged > $R/model_path"
    fi
    run_out=$("$HF" jobs run "$MODE" --name "fin-eval-$WHO" --flavor h200 --timeout "$TIMEOUT" --secrets HF_TOKEN \
      --label "final=$ENGINE8-eval-$WHO" -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -e HALO_FINAL_EVAL="${HALO_FINAL_EVAL:-0}" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$INPUTS:/inputs:ro" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/jobs/final_eval.py || { echo 'halo_sport not mounted' >&2; exit 97; }
        test -f /inputs/inputs_manifest.json || { echo 'inputs not mounted at /inputs' >&2; exit 97; }
        mkdir -p $R $OUT; cp /inputs/inputs_manifest.json $OUT/; date +%s > $OUT/start; df -h /tmp
        ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 \
          && { uv pip install -q --python /tmp/vllm/bin/python --no-deps lm-eval==0.4.9 \
               && uv pip install -q --python /tmp/vllm/bin/python langdetect immutabledict nltk packaging \
               || echo 'IFEval checker install FAILED: IFEval NOT SCORED'; } ) > /tmp/vllm_install.log 2>&1 &
        VLLM_PID=\$!
        $SETUP
        du -sh \$(cat $R/model_path) 2>/dev/null || true; df -h /tmp
        wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
        mkdir -p /tmp/fe_src && cp -r /workspace/halo_sport /tmp/fe_src/ && cd /tmp/fe_src
        RC=0
        PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/fe_src /tmp/vllm/bin/python -m halo_sport.jobs.final_eval run \
          --inputs /inputs $SEALED_FLAG --model \$(cat $R/model_path) --tokenizer $MODEL --name $WHO --out $R/fe/raw || RC=\$?
        if [ -d $R/fe ]; then
          echo FINAL_EVAL_${TAG}_RAW_B64_BEGIN; tar czf - -C $R fe | base64 -w 0; echo; echo FINAL_EVAL_${TAG}_RAW_B64_END
          tar czf $R/fe_raw.tgz -C $R fe
          for f in $R/fe/summary_$WHO.json $R/fe_raw.tgz; do
            [ -f \$f ] && { cp \$f $OUT/ || true; hf buckets cp \$f $BUCKET/final/$ENGINE8/$CAND/final_eval/$WHO/\$(basename \$f) || true; }
          done
        fi
        date +%s > $OUT/end; sync; sleep 60
        exit \$RC")
    echo "$run_out"
    if [ "$MODE" = --detach ]; then
      id=$(grep -oE '[0-9a-f]{24}' <<< "$run_out" | head -1)
      echo "JOB fin-eval-$WHO $id https://huggingface.co/jobs/$NS/$id"
      echo "check in 2 min: $HF jobs inspect $id ; $HF jobs logs $id | tail"
      echo "result: JOB=$id NAME=$WHO INPUTS=$INPUTS $0 fetch"
    else
      echo "dry run: nothing submitted. SUBMIT=1 ENGINE_COMMIT=$ENGINE_COMMIT INPUTS=$INPUTS $0 run $WHO submits 1x h200." >&2
    fi
    ;;

  fetch)
    JOB=${JOB:?set JOB}; NAME=${NAME:?set NAME}
    TAG=$(tr a-z A-Z <<< "$NAME")
    DEST=${DEST:-$INPUTS/../results/$NAME}
    mkdir -p "$DEST"
    "$HF" jobs logs "$JOB" > "$DEST/job.log"
    sed -n "/^FINAL_EVAL_${TAG}_BEGIN/,/^FINAL_EVAL_${TAG}_END/p" "$DEST/job.log" | sed '1d;$d' > "$DEST/summary_brief.json"
    sed -n "/^FINAL_EVAL_${TAG}_RAW_B64_BEGIN/,/^FINAL_EVAL_${TAG}_RAW_B64_END/p" "$DEST/job.log" | sed '1d;$d' | base64 -d | tar xzf - -C "$DEST"
    MODE_ARG=$( [ "$NAME" = base ] && echo factored || echo decision )
    "$PY" -m halo_sport.jobs.final_eval score --inputs "$INPUTS" $SEALED_FLAG --raw "$DEST/fe/raw" --mode "$MODE_ARG" \
      --out "$DEST/summary.json" > /dev/null
    echo "summary -> $DEST/summary.json (job copy: $DEST/fe/summary_$NAME.json)"
    ;;

  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
