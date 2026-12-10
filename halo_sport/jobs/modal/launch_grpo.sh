#!/usr/bin/env bash
# Launch one GRPO run on Modal (2x H200, one container): fill the placeholders of modal/grpo.sh, mount the code, the
# templates and the data, start it detached, and print the app id. Every value is required; nothing is guessed.
#   NAME=p4-parity CFG=halo_sport/jobs/grpo_phase2_gemma4.yaml ARM=full WEIGHTS= SEED=42 STEPS=135 STOP=60 SAVE=60 \
#   SFT_REPO=mrsladoje/halo-final-gemma4-sft-v5b-bb2bd150 SFT_REV=<full sha> REPO=<new repo | none> \
#   DATA=/abs/data/dir TIMEOUT_MIN=150 halo_sport/jobs/modal/launch_grpo.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${NAME:?}" "${CFG:?}" "${ARM:?}" "${SEED:?}" "${STEPS:?}" "${STOP:?}" "${SAVE:?}" "${SFT_REPO:?}" "${SFT_REV:?}" "${REPO:?}" "${DATA:?}" "${TIMEOUT_MIN:?}"
WEIGHTS=${WEIGHTS-}
[ ${#SFT_REV} = 40 ] || { echo "SFT_REV must be a full 40-character revision" >&2; exit 2; }
[ -f "$DATA/grpo.jsonl" ] && [ -f "$DATA/final_manifest.json" ] || { echo "DATA lacks grpo.jsonl or final_manifest.json" >&2; exit 2; }
[ -z "$(git status --porcelain -- halo_sport jinja-templates)" ] || { echo "commit halo_sport and jinja-templates first: the run records HEAD" >&2; exit 2; }
MODAL=${MODAL:-/Users/admin/.venvs/modal/bin/modal}
OUTDIR=${OUTDIR:-/Users/admin/Projects/white/data/phase4/runs}
mkdir -p "$OUTDIR"
JOB=$(mktemp -t grpo-$NAME).sh
sed -e "s|__CFG__|$CFG|" -e "s|__ARM__|$ARM|" -e "s|__WEIGHTS__|$WEIGHTS|" -e "s|__SEED__|$SEED|" -e "s|__STEPS__|$STEPS|" \
    -e "s|__STOP__|$STOP|" -e "s|__SAVE__|$SAVE|" -e "s|__SFT_REPO__|$SFT_REPO|" -e "s|__SFT_REV__|$SFT_REV|" -e "s|__REPO__|$REPO|" \
    halo_sport/jobs/modal/grpo.sh > "$JOB"
! grep -n "__[A-Z_]*__" "$JOB" || { echo "unfilled placeholder" >&2; exit 2; }
echo "REPO_COMMIT=$(git rev-parse HEAD) NAME=$NAME ARM=$ARM WEIGHTS=$WEIGHTS SEED=$SEED STEPS=$STEPS STOP=$STOP REPO=$REPO DATA=$DATA" | tee "$OUTDIR/$NAME.launch.txt"
cp "$JOB" "$OUTDIR/$NAME.job.sh"
HALO_SPAWN=1 HALO_IMAGE=grpo HALO_GPU=H200:2 HALO_TIMEOUT_MIN=$TIMEOUT_MIN \
HALO_MOUNTS="$PWD/halo_sport:/workspace/halo_sport,$PWD/jinja-templates:/workspace/jinja-templates,$DATA:/data" \
  nohup "$MODAL" run --detach halo_sport/jobs/modal_runner.py --script "$JOB" --name "$NAME" --local-out "$OUTDIR" \
  > "$OUTDIR/$NAME.modal.log" 2>&1 &
echo "launched $NAME: local log $OUTDIR/$NAME.modal.log"
