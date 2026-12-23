#!/usr/bin/env bash
# impact.sh: impact.py at 0.5 / 1 / 2.5 / 5 ms, with today's joint inertia (1.0) and with the real rotor inertia on hips and ankles
cd ~/mjlab-rhps1; rm -f logs/wm/out/impact_*.npz
for a in 0 1; do for dt in 0.005 0.0025 0.001 0.0005; do T=; [ $a = 1 ] && T=_real
  TAG=$T RHPS1_DRIVE_ARMATURE=$a RHPS1_PHYS_DT=$dt OMP_NUM_THREADS=3 bash scripts/wm/run.sh impact.py ${N:-160} 10 > logs/wm/out/impact_$dt$T.log 2>&1 || grep -E "Error" logs/wm/out/impact_$dt$T.log | tail -1
done; done; .venv/bin/python scripts/wm/impact_sum.py
