#!/usr/bin/env bash
# update.sh <recipe> <checkpoint tag> [parts=4]: one batch of rollouts in <parts> processes, then update_fit.py. CPU, about 10 min.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=${LAND_OFF:-0} RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
D=logs/learn/update_$2; mkdir -p $D; C=$(ls checkpoints/rhps1/$2/model_*.pt | head -1)
for i in $(seq 1 ${3:-4}); do LP_SEED=$i OMP_NUM_THREADS=3 .venv/bin/python scripts/learn/update_data.py $C $D/$i.pt > $D/$i.log 2>&1 & done; wait
grep -h "^saved\|Error" $D/*.log; .venv/bin/python scripts/learn/update_fit.py $C $D/*.pt
