#!/usr/bin/env bash
# Launch hf/grpo_eval.sh on 1x H200 (HF Jobs). ARMS entries are label:repo:step (label `parent` with repo `sft` and
# step 0 evaluates the SFT parent); each GRPO repo's sealed revision is resolved here, an unsealed repo is refused.
#   NAME=p4-pilot-eval SFT_REPO=... SFT_REV=<40> ARMS="parent:sft:0 s30:mrsladoje/<repo>:30" SUITES=pv,cp \
#   PV_PLAN=poolval:4:42:0.8 EV=<dir with pv/ s2/ c5e/ ...> TIMEOUT_MIN=60 [SUBMIT=1] halo_sport/jobs/hf/launch_grpo_eval.sh
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
: "${NAME:?}" "${SFT_REPO:?}" "${SFT_REV:?}" "${ARMS:?}" "${SUITES:?}" "${TIMEOUT_MIN:?}" "${EV:?}"
HUBPY=${HUBPY:-/Users/admin/.venvs/hfjobs/bin/python}
[ -z "$(git status --porcelain -- halo_sport)" ] || { echo "commit halo_sport first" >&2; exit 2; }
LIST=
for X in $ARMS; do
  NC=$(tr -cd : <<< "$X" | wc -c | tr -d " ")
  if [ "$NC" -ge 3 ]; then LIST="$LIST $X"; continue; fi  # resolved: label:repo:rev:step[:suites]
  L=${X%%:*}; REST=${X#*:}; REPO=${REST%:*}; S=${REST##*:}
  if [ "$L" = parent ]; then LIST="$LIST parent:sft:0:0"; continue; fi  # parent:<suites> is passed resolved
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
JOB=$(mktemp -t "eval-$NAME").sh
sed -e "s|__SFT_REPO__|$SFT_REPO|" -e "s|__SFT_REV__|$SFT_REV|" -e "s|__ARMS__|${LIST# }|" -e "s|__SUITES__|$SUITES|" \
  -e "s|__PV_PLAN__|${PV_PLAN:-}|" halo_sport/jobs/hf/grpo_eval.sh > "$JOB"
echo "REPO_COMMIT=$(git rev-parse HEAD) NAME=$NAME ARMS=${LIST# } SUITES=$SUITES EV=$EV"
NAME=$NAME TIMEOUT_MIN=$TIMEOUT_MIN MOUNTS="$EV:/ev" halo_sport/jobs/hf/hf_run.sh "$JOB"
