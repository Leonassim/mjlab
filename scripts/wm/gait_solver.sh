#!/usr/bin/env bash
# gait_solver.sh [ckpt link in pdloc] [N]: does a lazier contact solver change the walk or its landings? Slot 32, 9 s forward, 5 ms physics, solver iterations and
# line-search iterations 50/50, 10/20, 5/10 and 3/8; same numbers and code as on its real log (gait.py).
cd ~/mjlab-rhps1; C=${1:-ee.pt}; N=${2:-48}; D=logs/physdt/gait; mkdir -p $D
for c in 50,50 10,20 5,10 3,8; do
  GATE_ENV=scripts/stairs/pn4.env THREADS=3 bash scripts/stairs/probe.sh ../wm/gait.py pdloc $C "${C%.pt}_solver_$c" -- LEVEL=0 SMOKE_N=$N SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 \
    RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 RHPS1_ACTION_DELAY_MIN_MS=5 RHPS1_ACTION_DELAY_MS=25 RHPS1_SOLVER=$c > $D/${C%.pt}_solver_$c.txt 2>&1 &
done; wait; grep -h "^GAIT" $D/${C%.pt}_solver_*.txt; grep -hE "Error:" $D/${C%.pt}_solver_*.txt | head -3
