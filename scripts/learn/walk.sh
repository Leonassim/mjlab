#!/usr/bin/env bash
# walk.sh "<recipe>:<checkpoint tag>" ...: quick look at walkers in the training simulator, without noise, on correct motors: falls, leg vibration, landing
# speed, share of the commanded speed. Two at a time, about 3 min each. CKROOT: other checkpoint folder. Not a verdict: scripts/verify/verify.sh is.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"; CK=${CKROOT:-checkpoints/rhps1}
i=0
for x in "$@"; do
  ( stairs_env "$S/${x%%:*}.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt RHPS1_STAIRS_AUTO_P0=1 LEAK=0 OMP_NUM_THREADS=5
    .venv/bin/python scripts/learn/leak_test.py "$(ls $CK/${x#*:}/model_*.pt | head -1)" "${x#*:}" 2>&1 | grep "^LEAKTEST\|Error" | sed 's/^LEAKTEST/WALK/; s/correct motors    solver [0-9]*\/[0-9]* | //' ) &
  i=$((i + 1)); [ $((i % 2)) = 0 ] && wait
done; wait
