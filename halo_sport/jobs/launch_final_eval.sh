#!/usr/bin/env bash
# The single final frozen evaluation (PRD §5.3 invariant 6, §6.5; analysis_plan P1-P4 and the Dec 11 amendment) on
# Hugging Face Jobs: one 1x H200 job per model and suite. Models (MODEL_TABLE below, Phase 4 Step 3): base (factored),
# sft-v5g (1 hop: SFT adapter merged on the base), and 8 GRPO rows f101 f202 f303 c101 c202 c303 soup na101 (2 hops:
# sft-v5g merged on the base, then the checkpoint-60 adapter merged on top; both adapter SHA-256s checked in the job).
# Suites: `run` = the core sealed suite (final_eval.py: M1-M4, M6, P3, M5, M8, M10a + pairs; never M10b);
# `ladder` = the sealed transfer ladder (ladder_final.py: R1, R2 extras, R3; Mode A + Mode C) for base sft-v5g f303
# c303 soup. Each job samples every item set with seeds 42, 43, 44 (halo_sport/jobs/final_eval.py run), scores it, prints
# the summary between FINAL_EVAL_<NAME>_BEGIN/END and the raw completions (tar+gzip+base64) between
# FINAL_EVAL_<NAME>_RAW_B64_BEGIN/END, then copies the small files to the bucket with an explicit `hf buckets cp`.
#
#   MATCHES=development SEED_M1=7177       launch_final_eval.sh prepare      # CPU, this machine: build the inputs
#   INPUTS=<dir>                           launch_final_eval.sh plan         # CPU: item counts, token bound, cost
#   INPUTS=<dir> ENGINE_COMMIT=<sha>       launch_final_eval.sh run <model>           # core suite, one job
#   LINPUTS=<dir>                          launch_final_eval.sh ladder <model>        # ladder suite, one job
#   LBINPUTS=<dir>                         launch_final_eval.sh ladder_b <model>      # post-hoc Mode B control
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
# Phase 4 Step 3 rows (data/phase4/step3: stop2.json, soup/inputs.txt, eval_dl gate2 meta and adapter sha256 lines).
# name|repo|revision|checkpoint step|adapter sha256. The SFT row is the parent of every GRPO row (hop 1).
SFT_REPO=$NS/halo-final-gemma4-sft-v5g-$ENGINE8
SFT_REV=6ecce719901a2ec4010291b6ed44e396f186e2ca
SFT_SHA=8cd74fc6dad308abc74836b8ceb9f8981ad9e14c646a9ad7c8f1e230d322c501
MODEL_TABLE="
f101|$NS/halo-p4-rlv3-v4c-full101-$ENGINE8|98efb2fcbada1c90e0864139ee2afe78814fc73f|60|9135c7dd4724fd500aac2059c358f7d7aa243bfdde9c074e28288fca0c78b424
f202|$NS/halo-p4-rlv3-v4c-full202-$ENGINE8|fd55dadcb79587239c2a7552d625593c5214deb6|60|644d7b8b2683d7231b10d7474d20d5bfbcfba6b974adf8871b6c45bb1119c13b
f303|$NS/halo-p4-rlv3-v4c-full303-$ENGINE8|0e40b024128f0114f708efbd472345fec4e5949e|60|f06cb2a8a857f05a93551f791e7a338935113e4fa64f51f8bdec6e392948f9bd
c101|$NS/halo-p4-rlv3-v4c-choice101-$ENGINE8|6f7760d7e567e61b18d01f23b4b2ba5a527c43a3|60|791e4e86f7b03abd183782d68ab77f1dc2adce8f2e8237c22c42bff61aaaddf7
c202|$NS/halo-p4-rlv3-v4c-choice202-$ENGINE8|19d452f235a667ff3cd7446073e1e9ce18601eba|60|2fafe02f4795a69a0fd143fd5b87ddf3eaa22bc2876c1a578683dad8a6f8b81e
c303|$NS/halo-p4-rlv3-v4c-choice303-$ENGINE8|e7667558bb4f1f1bc16738cae42dcf421fb22093|60|074156a969b4587eb6032072ab29dd920618d89d989eb6965d132cf387ccbbde
soup|$NS/halo-p4-rlv3-v4c-soupfull-$ENGINE8|18f4cd9ada8f77db0184b5e1e0b2c9cf92ce0b7b|60|e95d52359df030304e2e49610c4bc8a7a88375a3581b0644b16131d2c866022a
na101|$NS/halo-p4-rlv3-v4c-noaudit101-$ENGINE8|5dc67b7d159d53d6caa3c9ea9c05d729794d4aae|60|337b91800d248b0fe91665aeec2f1fde205463a35d0cd6b52cd0fc4e9ad91612"
LADDER_MODELS="base sft-v5g f303 c303 soup"
HELD_OUT_SEED_M1=644952  # analysis_plan Amendment 1, A9 (fixed by rule before unblinding)
LEDGER=${LEDGER:-/Users/admin/Projects/white/data/final_sealed_eval/ledger.jsonl}
INPUTS=${INPUTS:-/Users/admin/Projects/white/data/final_eval/$MATCHES-${SEED_M1:-x}}
LINPUTS=${LINPUTS:-$INPUTS-ladder}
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

row_of() { grep "^$1|" <<< "$MODEL_TABLE" || true; }
known() { [ "$1" = base ] || [ "$1" = sft-v5g ] || [ -n "$(row_of "$1")" ]; }
# SETUP (job shell text): leaves the model path in $R/model_path. Hop 1: the sealed SFT adapter (sha256 checked)
# merged on the base. Hop 2 (GRPO rows): checkpoint-<step>/ of the row's repo at its revision (sha256 checked), its
# adapter_config pointed at the merged SFT dir, merged on top. Any hash mismatch exits 3 before vLLM starts.
model_setup() {
  local who=$1
  known "$who" || { echo "unknown model $who (base sft-v5g $(cut -d'|' -f1 <<< "$MODEL_TABLE" | tr '\n' ' '))" >&2; exit 2; }
  R=/tmp/run
  SETUP="echo base model; echo $MODEL > $R/model_path"
  [ "$who" = base ] && return 0
  SETUP="python -c \"import json; from huggingface_hub import hf_hub_download as d, snapshot_download as s; m=json.load(open(d('$SFT_REPO', '_verified.json', revision='$SFT_REV'))); print('SEALED SFT', json.dumps(m)); a=m['adapter']; s('$SFT_REPO', revision='$SFT_REV', local_dir='$R/sft-repo', allow_patterns=[a + '/*']); open('$R/sft_adapter','w').write('$R/sft-repo/' + a)\"
        got=\$(sha256sum \$(cat $R/sft_adapter)/adapter_model.safetensors | cut -c1-64); echo \"SHA_SFT \$got\"
        [ \"\$got\" = $SFT_SHA ] || { echo 'SFT adapter sha256 mismatch' >&2; exit 3; }
        echo SHA_SFT_OK
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$(cat $R/sft_adapter) --output_dir $R/sft-merged --device_map auto
        test -f $R/sft-merged/config.json || { echo 'SFT merge failed' >&2; exit 1; }
        echo $R/sft-merged > $R/model_path"
  [ "$who" = sft-v5g ] && return 0
  IFS='|' read -r _ GREPO GREV GSTEP GSHA <<< "$(row_of "$who")"
  SETUP="$SETUP
        python -c \"
import json
from huggingface_hub import snapshot_download as s
root = s('$GREPO', revision='$GREV', local_dir='$R/grpo-repo', allow_patterns=['checkpoint-$GSTEP/*', '_verified.json'])
ad = root + '/checkpoint-$GSTEP'; cfg = ad + '/adapter_config.json'; c = json.load(open(cfg))
print('GRPO adapter', ad, 'trained on', c.get('base_model_name_or_path')); c['base_model_name_or_path'] = '$R/sft-merged'
json.dump(c, open(cfg, 'w'), indent=1); open('$R/grpo_adapter', 'w').write(ad)\"
        got=\$(sha256sum \$(cat $R/grpo_adapter)/adapter_model.safetensors | cut -c1-64); echo \"SHA_GRPO \$got\"
        [ \"\$got\" = $GSHA ] || { echo 'GRPO adapter sha256 mismatch' >&2; exit 3; }
        echo SHA_GRPO_OK
        python scripts/after_training/merge_peft_adapters.py --adapter_dir \$(cat $R/grpo_adapter) --output_dir $R/grpo-merged --device_map auto
        test -f $R/grpo-merged/config.json || { echo 'GRPO merge failed' >&2; exit 1; }
        rm -rf $R/sft-merged; echo $R/grpo-merged > $R/model_path"
}
ledger() {  # append one submitted job to the session ledger (hf_spend.py --ledger)
  local id=$1 name=$2 tmin=$3
  mkdir -p "$(dirname "$LEDGER")"
  printf '{"run": "%s", "job_id": "%s", "flavor": "h200", "timeout_min": %s, "submitted": "%s"}\n' \
    "$name" "$id" "$tmin" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LEDGER"
}

case "$STAGE" in
  prepare)
    # CPU. M1 decisions (every layout) + M2 real passes, P3 pairs, SportD M3/M4, M6, the specialist's scores.
    [ "$MATCHES" = held_out ] && SEED_M1=${SEED_M1:-$HELD_OUT_SEED_M1}
    [ "$MATCHES" != held_out ] || [ "$SEED_M1" = "$HELD_OUT_SEED_M1" ] || { echo "held-out prepare uses only seed $HELD_OUT_SEED_M1" >&2; exit 2; }
    SEED_M1=${SEED_M1:?set SEED_M1 (development: e.g. 7177)}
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
    if [ -n "$SEALED_FLAG" ]; then
      # The sealed transfer sets M5, M8, M10a (+ M10a pairs, M5 twins), re-rendered; M10b is retired and never read.
      "$PY" -m halo_sport.jobs.final_eval prepare-transfer --inputs /Users/admin/Projects/white/data --out "$INPUTS" \
        $SEALED_FLAG > "$WORK/prepare_transfer.json"
      test ! -e "$INPUTS/eval/m10b" || { echo "m10b must never be prepared" >&2; exit 1; }
      # The ladder inputs (R1, M10a rows for Mode C, the poker prefix probe, the bet ladder, R3 questions)
      "$PY" -m halo_sport.jobs.ladder_final inputs --data-root /Users/admin/Projects/white/data --out "$LINPUTS" \
        $SEALED_FLAG > "$WORK/ladder_inputs.json"
    fi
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

  run|ladder|ladder_b)
    [ -n "$SEALED_FLAG" ] || [ "$MODE" = --dry-run ] || { echo "a submitted run needs FINAL=1 (the sealed run)" >&2; exit 2; }
    R=/tmp/run
    if [ "$STAGE" = run ]; then
      [ -f "$INPUTS/inputs_manifest.json" ] || { echo "no $INPUTS/inputs_manifest.json: run prepare first" >&2; exit 1; }
      "$PY" -m halo_sport.jobs.final_eval plan --inputs "$INPUTS" $SEALED_FLAG > /dev/null  # the seal, before any job
      TIMEOUT=${FE_TIMEOUT:-150m}; JOBNAME=fin-eval-$WHO; MNT="$INPUTS:/inputs:ro"; KIND=final_eval
      PREFIX=FINAL_EVAL
      CMD="-m halo_sport.jobs.final_eval run --inputs /inputs $SEALED_FLAG --model \$(cat $R/model_path) --tokenizer $MODEL --name $WHO --out $R/fe/raw"
    elif [ "$STAGE" = ladder_b ]; then
      # Post-hoc exact-prompt symmetry control (ladder_mode_b.py): Mode B on every ladder model, 3 seeds.
      grep -qw -- "$WHO" <<< "$LADDER_MODELS" || { echo "ladder_b: one of $LADDER_MODELS" >&2; exit 2; }
      LBINPUTS=${LBINPUTS:-/Users/admin/Projects/white/data/final_sealed_eval/ladder_mode_b/inputs}
      [ -f "$LBINPUTS/mode_b_manifest.json" ] || { echo "no $LBINPUTS/mode_b_manifest.json: ladder_mode_b inputs first" >&2; exit 1; }
      TIMEOUT=${FE_TIMEOUT:-75m}; JOBNAME=fin-ladderb-$WHO
      MNT="$LBINPUTS:/inputs:ro"; KIND=ladder_mode_b; PREFIX=LADDERB
      CMD="-m halo_sport.jobs.ladder_mode_b run --inputs /inputs $SEALED_FLAG --model \$(cat $R/model_path) --tokenizer $MODEL --name $WHO --out $R/fe/raw"
    else
      grep -qw -- "$WHO" <<< "$LADDER_MODELS" || { echo "ladder: one of $LADDER_MODELS" >&2; exit 2; }
      [ -f "$LINPUTS/ladder_manifest.json" ] || { echo "no $LINPUTS/ladder_manifest.json: run prepare first" >&2; exit 1; }
      if [ "$WHO" != base ] && [ ! -f "$LINPUTS/r3_candidates_manifest.json" ]; then
        echo "no shared R3 candidates: finish the base ladder job, then ladder_final freeze-candidates" >&2; exit 1
      fi
      TIMEOUT=${FE_TIMEOUT:-$( [ "$WHO" = base ] && echo 90m || echo 75m )}; JOBNAME=fin-ladder-$WHO
      MNT="$LINPUTS:/inputs:ro"; KIND=ladder; PREFIX=LADDER
      CMD="-m halo_sport.jobs.ladder_final run --inputs /inputs $SEALED_FLAG --model \$(cat $R/model_path) --tokenizer $MODEL --name $WHO --out $R/fe/raw"
    fi
    ENGINE_COMMIT=${ENGINE_COMMIT:-$(git rev-parse HEAD)}
    model_setup "$WHO"
    TMIN=${TIMEOUT%m}
    echo "$JOBNAME: timeout $TIMEOUT caps it at \$$(calc "$TMIN / 60 * $PRICE_H200")"
    if [ "$MODE" = --detach ]; then
      SNAP=/Users/admin/Projects/white/data/final_sealed_eval/_code/$JOBNAME-$(date +%Y%m%d%H%M%S)
      mkdir -p "$SNAP/code" && rsync -a ./halo_sport/ "$SNAP/code/halo_sport/" && CODE=$SNAP/code
    fi
    OUT=/outputs/final/$ENGINE8/$CAND/$KIND/$WHO
    TAG=$(tr a-z A-Z <<< "$WHO")
    run_out=$("$HF" jobs run "$MODE" --name "$JOBNAME" --flavor h200 --timeout "$TIMEOUT" --secrets HF_TOKEN \
      --label "final=$ENGINE8-$KIND-$WHO" -e HF_HOME=/tmp/hf -e ENGINE_COMMIT="$ENGINE_COMMIT" \
      -e HALO_FINAL_EVAL="${HALO_FINAL_EVAL:-0}" \
      -v "$CODE/halo_sport:/workspace/halo_sport:ro" -v "$MNT" -v "$BUCKET:/outputs" \
      "$TRAIN_IMAGE" -- bash -lc "set -euo pipefail
        test -f /workspace/halo_sport/jobs/final_eval.py || { echo 'halo_sport not mounted' >&2; exit 97; }
        echo HALO_FINAL_EVAL=\$HALO_FINAL_EVAL ENGINE_COMMIT=\$ENGINE_COMMIT
        mkdir -p $R/fe/raw $OUT; date +%s > $OUT/start; df -h /tmp
        # resume: a finished (set, seed) file of an earlier attempt of this job is kept
        if [ -d $OUT/fe/raw ]; then cp -r $OUT/fe/raw/. $R/fe/raw/ || true; echo RESUMED \$(ls $R/fe/raw | wc -l) files; fi
        ( uv venv -q -p 3.12 /tmp/vllm && uv pip install -q --python /tmp/vllm/bin/python vllm==0.32.0 \
          && { uv pip install -q --python /tmp/vllm/bin/python --no-deps lm-eval==0.4.9 \
               && uv pip install -q --python /tmp/vllm/bin/python langdetect immutabledict nltk packaging \
               || echo 'IFEval checker install FAILED: IFEval NOT SCORED'; } ) > /tmp/vllm_install.log 2>&1 &
        VLLM_PID=\$!
        $SETUP
        du -sh \$(cat $R/model_path) 2>/dev/null || true; df -h /tmp
        wait \$VLLM_PID || { tail -30 /tmp/vllm_install.log; exit 1; }
        echo SETUP_DONE \$(date +%T)
        ( while sleep 300; do mkdir -p $OUT/fe/raw; cp -r $R/fe/raw/. $OUT/fe/raw/ || true; done ) &
        mkdir -p /tmp/fe_src && cp -r /workspace/halo_sport /tmp/fe_src/ && cd /tmp/fe_src
        RC=0
        PATH=/tmp/vllm/bin:\$PATH PYTHONPATH=/tmp/fe_src /tmp/vllm/bin/python $CMD || RC=\$?
        pkill -f 'vllm serve' || true
        if [ -d $R/fe ]; then
          echo ${PREFIX}_${TAG}_RAW_B64_BEGIN; tar czf - -C $R fe | base64 -w 0; echo; echo ${PREFIX}_${TAG}_RAW_B64_END
          tar czf $R/fe_raw.tgz -C $R fe
          mkdir -p $OUT/fe/raw; cp -r $R/fe/raw/. $OUT/fe/raw/ || true
          for f in $R/fe/summary_$WHO.json $R/fe_raw.tgz; do
            if [ -f \$f ]; then cp \$f $OUT/ || true; hf buckets cp \$f $BUCKET/final/$ENGINE8/$CAND/$KIND/$WHO/\$(basename \$f) || true; fi
          done
        fi
        echo JOB_RC \$RC
        date +%s > $OUT/end; sync; sleep 20
        exit \$RC")
    echo "$run_out"
    if [ "$MODE" = --detach ]; then
      id=$(grep -oE '[0-9a-f]{24}' <<< "$run_out" | head -1)
      [ -n "$id" ] && ledger "$id" "$JOBNAME" "$TMIN"
      echo "JOB $JOBNAME $id https://huggingface.co/jobs/$NS/$id"
    else
      echo "dry run: nothing submitted (SUBMIT=1 submits 1x h200)." >&2
    fi
    ;;

  fetch)
    JOB=${JOB:?set JOB}; NAME=${NAME:?set NAME}; KIND=${KIND:-final_eval}
    TAG=$(tr a-z A-Z <<< "$NAME"); PREFIX=FINAL_EVAL; [ "$KIND" = ladder ] && PREFIX=LADDER; [ "$KIND" = ladder_mode_b ] && PREFIX=LADDERB
    DEST=${DEST:-/Users/admin/Projects/white/data/final_sealed_eval/$KIND/$NAME}
    mkdir -p "$DEST"
    "$HF" jobs logs "$JOB" > "$DEST/job.log"
    sed -n "/^${PREFIX}_${TAG}_RAW_B64_BEGIN/,/^${PREFIX}_${TAG}_RAW_B64_END/p" "$DEST/job.log" | sed '1d;$d' | base64 -d | tar xzf - -C "$DEST"
    if [ "$KIND" = ladder ] || [ "$KIND" = ladder_mode_b ]; then echo "$KIND raw -> $DEST/fe/raw"; exit 0; fi
    sed -n "/^FINAL_EVAL_${TAG}_BEGIN/,/^FINAL_EVAL_${TAG}_END/p" "$DEST/job.log" | sed '1d;$d' > "$DEST/summary_brief.json"
    MODE_ARG=$( [ "$NAME" = base ] && echo factored || echo decision )
    "$PY" -m halo_sport.jobs.final_eval score --inputs "$INPUTS" $SEALED_FLAG --raw "$DEST/fe/raw" --mode "$MODE_ARG" \
      --out "$DEST/summary.json" > /dev/null
    echo "summary -> $DEST/summary.json (job copy: $DEST/fe/summary_$NAME.json)"
    ;;

  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
