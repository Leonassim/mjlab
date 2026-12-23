#!/usr/bin/env bash
# physdt.sh [pid to wait for]: does the physics step change what a policy does? avgod74000 (trained at 2.5 ms) on flat ground and on two
# pyramids, 50 Hz policy, 1 / 2.5 / 4 / 5 ms, exact map, same seed. The replay on real logs is replay.py with RHPS1_PHYS_DT.
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
cd ~/mjlab-rhps1; D=logs/physdt; mkdir -p $D
N="RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0"; F="RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0"
run() { l=$1; dt=$2; dec=$3; shift 3; GATE_ENV=scripts/stairs/ob4.env DS_IT=47006 THREADS=3 bash scripts/stairs/probe.sh fielddiag.py obloc model_74000.pt $l -- \
  SMOKE_N=${SN:-96} SMOKE_T=33 SEED=3 $N RHPS1_PHYS_DT=$dt RHPS1_DECIMATION=$dec "$@" > $D/$l.txt 2>&1; }
for c in "1 0.001 20" "2.5 0.0025 8" "4 0.004 5" "5 0.005 4"; do set -- $c
  run flat_$1 $2 $3 LEVEL=0 RHPS1_STAIRS_OBST_SLOPE=0.02 $F & run pyr3_$1 $2 $3 FAM=pyr LEVEL=3 & run pyr6_$1 $2 $3 FAM=pyr LEVEL=6 & run push_$1 $2 $3 LEVEL=0 RHPS1_STAIRS_OBST_SLOPE=0.02 $F RHPS1_PUSH_SCALE=2 &
  wait
done
for s in flat push pyr3 pyr6; do for d in 1 2.5 4 5; do echo "## $s $d ms"; grep -hE -A1 "FIELDDIAG|Error" $D/${s}_$d.txt | cut -c1-260 | tail -2; done; done
