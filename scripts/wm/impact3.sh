#!/usr/bin/env bash
# impact3.sh [pid]: the candidate plant: knee and hip-yaw cascades, rotors on the motor side (RHPS1_DRIVE_ROTOR), sole softness 20-60 ms, at
# 0.5 / 1 / 2.5 / 4 / 5 ms (4 ms: landings only, the replay reads 200 Hz targets). Landings, then the 0.5 s replay on unseen logs.
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 10; done
cd ~/mjlab-rhps1; O=logs/wm/out; B="RHPS1_DRIVE_ROT=CROTCH_Y,KNEE RHPS1_DRIVE_ROTOR=1"
imp() { T=$1; dt=$2; shift 2; env TAG=_$T RHPS1_PHYS_DT=$dt OMP_NUM_THREADS=3 $B "$@" bash scripts/wm/run.sh impact.py 160 10 > $O/impact_${dt}_$T.log 2>&1 || echo "$T $dt $(grep Error $O/impact_${dt}_$T.log | tail -1)"; }
rep() { T=$1; dt=$2; shift 2; env RHPS1_PHYS_DT=$dt OMP_NUM_THREADS=3 $B "$@" bash scripts/wm/run.sh replay.py 150 10 100 > $O/replay3_${T}_$dt.log 2>&1
  echo "== replay unseen, $T $dt: $(awk "/^test delay/{p=1;next} /frozen/{p=0} p" $O/replay3_${T}_$dt.log | grep -E "encoders|knee|pelvis|gyro|sim s" | awk '{print $1,$(NF)}' | tr '\n' ' ')"; }
for dt in 0.0005 0.001 0.0025 0.005; do imp rotor $dt; done
for t in 30 40 50 60; do imp rotorsol$t 0.0025 RHPS1_FOOT_SOLREF=0.0${t},1; done
for dt in 0.0005 0.001 0.005; do imp rotorsol40 $dt RHPS1_FOOT_SOLREF=0.040,1; done
.venv/bin/python scripts/wm/impact_sum.py
for dt in 0.001 0.0025 0.005; do rep rotor $dt; rep rotorsol40 $dt RHPS1_FOOT_SOLREF=0.040,1; done
