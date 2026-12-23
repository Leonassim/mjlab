#!/usr/bin/env bash
# dt5.sh: with the robot's own hip stiffness (5800-8500 N.m/rad) the policy walks the same at 1, 2.5, 4 and 5 ms (2, 3, 3, 4 falls for 93 robots in 20 s).
# Before training at 5 ms: exploration noise, double pushes, step edges, and the 0.5 s replay of unseen real logs.
cd ~/mjlab-rhps1; O=logs/wm/out; D=logs/physdt
H="RHPS1_SERIES_K_CROTCH_P=5800,8500 RHPS1_SERIES_K_CROTCH_R=5800,8500 RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10 RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10"
P="RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_LINK_ARMATURE=0.03 RHPS1_SERIES_K_KNEE=7000,10300 RHPS1_SERIES_DAMP_KNEE=0.01,0.04"
N="RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0"; F="LEVEL=0 RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_OBST_SLOPE=0.02"
fl() { l=$1; dt=$2; dec=$3; shift 3; GATE_ENV=scripts/stairs/pn1.env THREADS=3 bash scripts/stairs/probe.sh fielddiag.py pdloc pna.pt $l -- SMOKE_N=96 SMOKE_T=20 SEED=3 RHPS1_PHYS_DT=$dt RHPS1_DECIMATION=$dec $N $F RHPS1_STAIRS_SAT_T0=0 $H "$@" > $D/$l.txt 2>&1; }
py() { l=$1; dt=$2; dec=$3; GATE_ENV=scripts/stairs/ob4.env DS_IT=47006 THREADS=3 bash scripts/stairs/probe.sh fielddiag.py obloc model_74000.pt $l -- SMOKE_N=96 SMOKE_T=33 SEED=3 FAM=pyr LEVEL=3 $N RHPS1_PHYS_DT=$dt RHPS1_DECIMATION=$dec $P $H > $D/$l.txt 2>&1; }
rep() { env RHPS1_PHYS_DT=$1 OMP_NUM_THREADS=3 RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 WMKNEE=8600 RHPS1_LINK_ARMATURE=0.03 bash scripts/wm/run.sh replay.py 150 10 100 > $O/replay5_$1.log 2>&1
  echo "== replay unseen $1: $(awk "/^test delay/{p=1;next} /frozen/{p=0} p" $O/replay5_$1.log | grep -E "encoders|knee|pelvis|gyro" | awk '{print $1,$(NF)}' | tr '\n' ' ')"; }
rep 0.001 & rep 0.0025 & rep 0.005 & wait
for c in "1 0.001 20" "2.5 0.0025 8" "4 0.004 5" "5 0.005 4"; do set -- $c; fl hsn_$1 $2 $3 NOISE=1 & done; wait
for c in "2.5 0.0025 8" "5 0.005 4"; do set -- $c; fl hsp_$1 $2 $3 RHPS1_PUSH_SCALE=1 & py hsy_$1 $2 $3 & done; wait
for l in hsn_1 hsn_2.5 hsn_4 hsn_5 hsp_2.5 hsp_5 hsy_2.5 hsy_5; do echo "## $l ms"; grep -hE -A2 "FIELDDIAG|Error" $D/$l.txt | sed -E 's/ \| last second.*//; s/ \| fall times.*//' | cut -c1-190 | tail -3; done
