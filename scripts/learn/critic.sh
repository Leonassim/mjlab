#!/usr/bin/env bash
# critic.sh <recipe> <checkpoint tag> [parts=4]: critic_data.py in <parts> processes, then critic_fit.py. CPU, about 20 min.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=${LAND_OFF:-0} RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
D=logs/learn/critic_$2; mkdir -p $D
for i in $(seq 1 ${3:-4}); do LP_SEED=$i OMP_NUM_THREADS=3 .venv/bin/python scripts/learn/critic_data.py "$(ls checkpoints/rhps1/$2/model_*.pt | head -1)" $D/$i.npz > $D/$i.log 2>&1 & done; wait
grep -h "^saved\|Error" $D/*.log; .venv/bin/python scripts/learn/critic_fit.py $D/*.npz
