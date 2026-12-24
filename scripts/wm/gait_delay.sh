#!/usr/bin/env bash
# gait_delay.sh [ckpt link in pdloc] [N]: which command delay gives the robot's lag at a 5 ms physics step. Slot 32 walks 9 s forward with the delay drawn in
# 0-20, 5-25 and 10-30 ms; same numbers and code as on its real log of 2026-12-18 (gait.py): the robot's joints follow 95 ms behind their target.
cd ~/mjlab-rhps1; C=${1:-ee.pt}; N=${2:-48}; D=logs/physdt/gait; mkdir -p $D
for c in "0 20" "5 25" "10 30"; do set -- $c
  GATE_ENV=scripts/stairs/pn4.env THREADS=4 bash scripts/stairs/probe.sh ../wm/gait.py pdloc $C "${C%.pt}_delay_$1-$2ms" -- LEVEL=0 SMOKE_N=$N SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 \
    RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 RHPS1_ACTION_DELAY_MIN_MS=$1 RHPS1_ACTION_DELAY_MS=$2 > $D/${C%.pt}_delay_$1.txt 2>&1 &
done; wait; grep -h "^GAIT" $D/${C%.pt}_delay_{0,5,10}.txt; grep -hE "Error:" $D/${C%.pt}_delay_{0,5,10}.txt | head -3
