#!/usr/bin/env bash
# linkarm.sh: smallest link-side armature that keeps the explicit hidden springs stable over the training ranges and the landings faithful.
# (rotors on the motor side; 0 topples avgn3500 51/45 robots in 8 s, 0.05 only 8, against 7 on the old plant)
cd ~/mjlab-rhps1; O=logs/wm/out; D=logs/stairs_runs/noise
K="RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 WMKNEE=8600 RHPS1_PHYS_DT=0.0025"
H="RHPS1_SERIES_K_CROTCH_P=5800,8500 RHPS1_SERIES_K_CROTCH_R=5800,8500 RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10 RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10"
imp() { env TAG=_link$1 RHPS1_LINK_ARMATURE=$1 $K OMP_NUM_THREADS=3 bash scripts/wm/run.sh impact.py 160 10 > $O/impact_link$1.log 2>&1 || grep Error $O/impact_link$1.log | tail -1; }
run() { l=$1; shift; GATE_ENV=scripts/stairs/pn1.env THREADS=3 bash scripts/stairs/probe.sh fielddiag.py pdloc n.pt $l -- LEVEL=0 SMOKE_N=48 SMOKE_T=8 SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 \
  RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 NOISE=1 "$@" > $D/$l.txt 2>&1; }
(imp 0.02; imp 0.05; imp 0.1) & run w_l02 RHPS1_LINK_ARMATURE=0.02 & run w_l05_hips RHPS1_LINK_ARMATURE=0.05 $H & run w_l02_hips RHPS1_LINK_ARMATURE=0.02 $H & wait
.venv/bin/python scripts/wm/impact_sum.py | grep -E "peak|ROBOT|final|link" | cut -c1-200
for l in w_l02 w_l02_hips w_l05_hips; do echo "## $l"; grep -hE -A2 "FIELDDIAG|Error" $D/$l.txt | sed -E 's/ \| last second.*//; s/ \| fall times.*//; s/, share of walking time//' | cut -c1-220 | tail -3; done
