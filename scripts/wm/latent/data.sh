#!/usr/bin/env bash
# data.sh: six sets of walks and falls (three walkers, no push, instant pushes and slow leaning pushes) into logs/wm/latent. CPU, three at a time.
source "$(dirname "${BASH_SOURCE[0]}")/../../stairs/common.sh"; cd "$REPO"; D=logs/wm/latent; mkdir -p $D
one() { ( export CZ_IT=29000; stairs_env "$S/$1.env"; export RHPS1_STAIRS_WSCHED= RHPS1_STAIRS_AUTO= RHPS1_ACTION_DELAY_MIN_MS=5 RHPS1_ACTION_DELAY_MS=25 RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt \
    RHPS1_STAIRS_ONE_LEG_T=0 RHPS1_STAIRS_SAT_T=0 RHPS1_LEAN_N=$3 RHPS1_PUSH_SCALE=$4 WM_SEED=$5 OMP_NUM_THREADS=5
  .venv/bin/python scripts/wm/latent/data.py "$(ls {checkpoints/rhps1,logs/verify/ck/checkpoints/rhps1}/$2/model_*.pt 2>/dev/null | head -1)" $D/$2_l$3_p$4_s$5.npz 2>&1 | grep "^saved\|Error" ) & }
one pn4 avgee29000 0 0.05 1; one pn4 avgee29000 60 0.4 2; one pq1 avgpq1500 40 0.4 3; wait
one pn4 avgee29000 40 0.8 4; one pn4 avgpnd3500 30 0.4 5; one pq1 avgpq1500 0 0.05 6; wait
