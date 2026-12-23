#!/usr/bin/env bash
# gait_dt.sh [ckpt link in pdloc] [N]: does the physics step change the walk itself? The policy proven on the robot (slot 32, avgee29000 = ee.pt) walks 9 s
# forward at 1, 2.5 and 5 ms on the corrected plant with the robot's hips; same numbers, same code as on its real log of 2026-12-18 (gait.py).
cd ~/mjlab-rhps1; C=${1:-ee.pt}; N=${2:-48}; D=logs/physdt/gait; mkdir -p $D
for c in "1 0.001 20" "2.5 0.0025 8" "5 0.005 4"; do set -- $c
  GATE_ENV=scripts/stairs/pn1.env THREADS=4 bash scripts/stairs/probe.sh ../wm/gait.py pdloc $C "${C%.pt}_$1ms" -- LEVEL=0 SMOKE_N=$N SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 \
    RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 RHPS1_SERIES_K_CROTCH_P=5800,8500 RHPS1_SERIES_K_CROTCH_R=5800,8500 \
    RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10 RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10 RHPS1_PHYS_DT=$2 RHPS1_DECIMATION=$3 > $D/${C%.pt}_$1.txt 2>&1 &
done; wait; grep -h "^GAIT" $D/${C%.pt}_{1,2.5,5}.txt; grep -hE "Error:" $D/${C%.pt}_{1,2.5,5}.txt | head -3
