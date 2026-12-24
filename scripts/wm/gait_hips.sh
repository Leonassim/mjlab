#!/usr/bin/env bash
# gait_hips.sh <ckpt link in pdloc> <recipe> [recipe]...: one policy in the training simulator under each recipe's plant, 5 ms: a 9 s walk (gait.py) and 93 robots with pushes for 20 s.
cd ~/mjlab-rhps1 || exit 1
C=$1; shift
D=logs/physdt/gait; mkdir -p "$D"
X=(LEVEL=0 SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0
  RHPS1_STAIRS_OBST_SLOPE=0.02 RHPS1_STAIRS_AUTO_P0=1 RHPS1_PHYS_DT=0.005 RHPS1_DECIMATION=4)
for r in "$@"; do
  GATE_ENV=scripts/stairs/$r.env THREADS=3 bash scripts/stairs/probe.sh ../wm/gait.py pdloc "$C" "hips_$r" -- "${X[@]}" SMOKE_N=48 > "$D/hips_$r.txt" 2>&1 &
  GATE_ENV=scripts/stairs/$r.env THREADS=3 bash scripts/stairs/probe.sh fielddiag.py pdloc "$C" "hipsf_$r" -- "${X[@]}" SMOKE_N=96 SMOKE_T=20 > "$D/hipsf_$r.txt" 2>&1 &
done
wait
for r in "$@"; do
  echo "== $r"
  grep -hE "^GAIT|Error" "$D/hips_$r.txt" | cut -c1-400
  grep -hE -A1 "^FIELDDIAG|Error" "$D/hipsf_$r.txt" | cut -c1-200
done
