#!/usr/bin/env bash
# leak.sh "<recipe>:<checkpoint tag>" ...: leak_test.py for each policy, both ways, two at a time (CPU).
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
for x in "$@"; do for l in 0 1; do
  ( stairs_env "$S/${x%%:*}.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt LEAK=$l OMP_NUM_THREADS=5
    .venv/bin/python scripts/learn/leak_test.py "$(ls checkpoints/rhps1/${x#*:}/model_*.pt | head -1)" "${x#*:}" 2>&1 | grep "^LEAKTEST\|Error" ) &
done; wait; done
