#!/usr/bin/env bash
# control2.sh <label> <onnx> [slot=27] [heights]: stairs cells + flat walk, realistic plant
cd ~/mjlab-rhps1; n=$1; o=$2; export RLQP_BENCH_POLICY_INDEX=${3:-27}; H=${4:-0.04 0.06 0.08}
export RLQP_BENCH_DELAY_MS=10 RLQP_BENCH_POLICY_STEP=0.02 RLQP_BENCH_POSTURE_K=${K:-1000} MC_MUJOCO_RHPS1_K_HIP=7000 MC_MUJOCO_RHPS1_C_HIP=30 MC_MUJOCO_RHPS1_CHEST_MASS_ADD=5 MC_MUJOCO_RHPS1_CHEST_COM_X=-0.037 DUR=35
for h in $H; do for g in "0.30 0" "0.38 0" "0.46 0" "1.0 -30" "1.0 30"; do read -r G Y <<< "$g"
  r=$(RLQP_STAIRS_GAP=$G RLQP_STAIRS_YAW_DEG=$Y HS=$h VSTS=2.0 bash scripts/stairs/relbench.sh $o x 2>&1 | grep -E '^  20|^EDGE' | grep -oE 'landings [0-9]+|nosing [0-9]+|fall +(none|[0-9.]+)|platform [01]|down [01]' | tr -s ' ' | tr '\n' ' ')
  echo "$n h$h gap$G yaw$Y: ${r:-NO RESULT}"; done; done
