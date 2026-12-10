#!/usr/bin/env bash
# Launch modal/grpo_eval.sh on 1x H200. ARMS entries are label:repo:step; this script resolves each repo's sealed
# revision (the commit that wrote _verified.json) and refuses an unsealed repo.
#   NAME=p4-eval-parity SFT_REPO=... SFT_REV=<40 chars> ARMS="par42-60:mrsladoje/<repo>:60" SUITES=g2,sp,s2 TIMEOUT_MIN=90 \
#   halo_sport/jobs/modal/launch_grpo_eval.sh      (SUITES=pv needs PV_PLAN and EV with a pv/ folder)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${NAME:?}" "${SFT_REPO:?}" "${SFT_REV:?}" "${ARMS:?}" "${SUITES:?}" "${TIMEOUT_MIN:?}"
EV=${EV:-/Users/admin/Projects/white/data/phase3/stage2/ev}
HUBPY=${HUBPY:-/Users/admin/.venvs/hfjobs/bin/python}
MODAL=${MODAL:-/Users/admin/.venvs/modal/bin/modal}
OUTDIR=${OUTDIR:-/Users/admin/Projects/white/data/phase4/eval}
[ -z "$(git status --porcelain -- halo_sport)" ] || { echo "commit halo_sport first" >&2; exit 2; }
LIST=
for X in $ARMS; do
  L=${X%%:*}; REST=${X#*:}; REPO=${REST%:*}; S=${REST##*:}
  REV=$("$HUBPY" -c "
import sys
from huggingface_hub import HfApi
api = HfApi()
s = [c for c in api.list_repo_commits('$REPO') if c.title.startswith('verified:')]
if not s or not api.file_exists('$REPO', '_verified.json', revision=s[0].commit_id) or not api.file_exists('$REPO', 'checkpoint-$S/adapter_model.safetensors', revision=s[0].commit_id):
    sys.exit(3)
print(s[0].commit_id)") || { echo "$REPO not sealed or no checkpoint-$S" >&2; exit 1; }
  LIST="$LIST $L:$REPO:$REV:$S"
done
mkdir -p "$OUTDIR"
JOB=$(mktemp -t eval-$NAME).sh
sed -e "s|__SFT_REPO__|$SFT_REPO|" -e "s|__SFT_REV__|$SFT_REV|" -e "s|__ARMS__|${LIST# }|" -e "s|__SUITES__|$SUITES|" -e "s|__PV_PLAN__|${PV_PLAN:-}|" \
  halo_sport/jobs/modal/grpo_eval.sh > "$JOB"
echo "REPO_COMMIT=$(git rev-parse HEAD) NAME=$NAME ARMS=${LIST# } SUITES=$SUITES" | tee "$OUTDIR/$NAME.launch.txt"
cp "$JOB" "$OUTDIR/$NAME.job.sh"
HALO_SPAWN=1 HALO_IMAGE=train HALO_GPU=H200 HALO_TIMEOUT_MIN=$TIMEOUT_MIN \
HALO_MOUNTS="$PWD/halo_sport:/workspace/halo_sport,$EV:/ev" \
  nohup "$MODAL" run --detach halo_sport/jobs/modal_runner.py --script "$JOB" --name "$NAME" --local-out "$OUTDIR" \
  > "$OUTDIR/$NAME.modal.log" 2>&1 &
echo "launched $NAME: local log $OUTDIR/$NAME.modal.log"
