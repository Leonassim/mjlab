#!/usr/bin/env bash
# dt4.sh: is 4 ms (5 physics steps per 50 Hz policy step instead of 8) as good as 2.5 ms on the plant kept in docs/simulation/plant.md?
# Landings against the robot, then a policy on flat ground, quiet and pushed, with the training ranges of the hidden springs.
cd ~/mjlab-rhps1; O=logs/wm/out; D=logs/physdt; mkdir -p $D
K="RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 WMKNEE=8600 RHPS1_LINK_ARMATURE=0.03"
imp() { env TAG=_new RHPS1_PHYS_DT=$1 $K OMP_NUM_THREADS=3 bash scripts/wm/run.sh impact.py 160 10 > $O/impact_new_$1.log 2>&1 || grep Error $O/impact_new_$1.log | tail -1; }
run() { l=$1; dt=$2; dec=$3; shift 3; GATE_ENV=scripts/stairs/pn1.env THREADS=3 bash scripts/stairs/probe.sh fielddiag.py pdloc n.pt $l -- LEVEL=0 SMOKE_N=96 SMOKE_T=20 SEED=3 RHPS1_PHYS_DT=$dt RHPS1_DECIMATION=$dec \
  RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 "$@" > $D/$l.txt 2>&1; }
imp 0.001 & imp 0.0025 & imp 0.004 & imp 0.005 & wait
.venv/bin/python scripts/wm/impact_sum.py | grep -E "peak|ROBOT|new" | cut -c1-200
for c in "1 0.001 20" "2.5 0.0025 8" "4 0.004 5"; do set -- $c; run n_$1 $2 $3 & run nn_$1 $2 $3 NOISE=1 & done; wait
for c in "1 0.001 20" "2.5 0.0025 8" "4 0.004 5"; do set -- $c; run np_$1 $2 $3 RHPS1_PUSH_SCALE=1; done
for l in n nn np; do for d in 1 2.5 4; do echo "## $l $d ms"; grep -hE -A2 "FIELDDIAG|Error" $D/${l}_$d.txt | sed -E 's/ \| last second.*//; s/ \| fall times.*//; s/, share of walking time//' | cut -c1-220 | tail -3; done; done
