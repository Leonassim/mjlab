#!/usr/bin/env bash
# landing_sim.sh "<label> <VAR=VAL>..." ...: slot 1 walks once in mc_mujoco per case (drives 0.70, hip spring 7000, 15 ms of delay unless changed), then landing.py on each log.
cd ~/mjlab-rhps1 || exit 1
export PATH=$HOME/ff_drive/shim:$PATH MC_MUJOCO_RHPS1_K_KNEE=8600 MC_MUJOCO_RHPS1_C_KNEE=8 RHPS1_LEG_ARMATURE=0.03 MC_MUJOCO_RHPS1_DRIVE_ROT=KNEE MC_MUJOCO_RHPS1_C_HIP=30 MC_MUJOCO_RHPS1_K_HIP=7000
export MC_MUJOCO_RHPS1_DRIVE_SCALE=0.70 RLQP_BENCH_POSTURE_K=1000 RLQP_BENCH_POLICY_STEP=0.02 BASE_SLOT=1 RLQP_BENCH_DELAY_MS=15
K=$PWD/logs/wm/landing; mkdir -p "$K"
for c in "$@"; do read -r -a w <<< "$c"
  ( env "${w[@]:1}" KEEP_LOGS="$K" bash scripts/verify/sbx.sh bash scripts/stairs/walkbench.sh "${POLICY:-1}" "${w[0]}" < /dev/null > "$K/${w[0]}.walk" 2>&1
    .venv/bin/python scripts/wm/landing.py "${w[0]}=$K/${w[0]}.bin" > "$K/${w[0]}.txt" 2>&1 ) &
done; wait
for c in "$@"; do n=${c%% *}; cut -c1-60 "$K/$n.walk" | tail -1; grep -v steps "$K/$n.txt" | cut -c1-275; done
