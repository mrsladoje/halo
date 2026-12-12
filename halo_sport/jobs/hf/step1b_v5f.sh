# Phase 4 one-shot sft-v5f on one warm HF Jobs H200 (user request Dec 10): modal/sft_v5e.sh with parent sealed
# sft-v5@b3f0f31f (r32 + new r32 = r64 joined) and TAG=v5f, then modal/sft_eval_p4.sh TAG=v5f: copy5e, s2 (pairs5d,
# copy5d, shared_prefix), Gate 2 gate2-v4, spike suite (cdev unhinted + frozen proxy_dice). Inputs: /data = v5f data,
# /ev = data/phase4/ev_p4.
set -uo pipefail
cd /workspace
O=$HALO_OUT; mkdir -p $O
J=/workspace/halo_sport/jobs
sed -e 's|__TAG__|v5f|' \
    -e 's|^INIT_REPO=.*|INIT_REPO=mrsladoje/halo-sport-gemma4-stage1-format-sft|' \
    -e 's|^INIT_REV=.*|INIT_REV=b3f0f31f98daf68183e74bf91b6745beda027f2e|' $J/modal/sft_v5e.sh > /tmp/sft.sh
grep -n "^INIT_REPO\|^INIT_REV\|^TAG" /tmp/sft.sh
echo "STEP1B_SFT_START $(date +%T)"
HALO_OUT=$O/sft bash /tmp/sft.sh; RC=$?
echo "STEP1B_SFT_RC $RC $(date +%T)"
[ $RC = 0 ] || exit 1
rm -rf /tmp/run/repo /tmp/run/merged /tmp/run/adapter_path
sed -e "s|__TAG__|v5f|" $J/modal/sft_eval_p4.sh > /tmp/ev.sh
echo "STEP1B_EVAL_START $(date +%T)"
HALO_OUT=$O/ev_v5f bash /tmp/ev.sh
echo "STEP1B_EVAL_RC $? $(date +%T)"
