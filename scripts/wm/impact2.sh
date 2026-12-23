#!/usr/bin/env bash
# impact2.sh: landings and 0.5 s replay with the knee and hip-yaw motors modelled too (rot), with every leg joint at its real rotor inertia
# (full), and with softer soles (sol40 / sol60 ms, MuJoCo default 20). Compare with impact.sh.
cd ~/mjlab-rhps1; O=logs/wm/out
one() { T=$1; dt=$2; shift 2; env TAG=_$T RHPS1_PHYS_DT=$dt OMP_NUM_THREADS=3 "$@" bash scripts/wm/run.sh impact.py 160 10 > $O/impact_${dt}_$T.log 2>&1 || grep Error $O/impact_${dt}_$T.log | tail -1; grep -hoE "solref \[[^]]*\]|'L_CROTCH_Y.*" $O/impact_${dt}_$T.log | head -3 | tr '\n' ' '; echo "<- $T $dt"; }
ROT="RHPS1_DRIVE_ROT=CROTCH_Y,KNEE"; A=RHPS1_DRIVE_ARMATURE=1
one rot 0.0025 $ROT; one full 0.0025 $ROT $A; one full 0.001 $ROT $A; one full 0.005 $ROT $A
one fullsol40 0.0025 $ROT $A RHPS1_FOOT_SOLREF=0.04,1; one fullsol60 0.0025 $ROT $A RHPS1_FOOT_SOLREF=0.06,1; one sol40 0.0025 RHPS1_FOOT_SOLREF=0.04,1
.venv/bin/python scripts/wm/impact_sum.py
for c in "now X=1" "real $A" "rot $ROT" "full $ROT $A" "fullsol40 $ROT $A RHPS1_FOOT_SOLREF=0.04,1"; do set -- $c; n=$1; shift
  env RHPS1_PHYS_DT=0.0025 OMP_NUM_THREADS=3 "$@" bash scripts/wm/run.sh replay.py 150 10 100 > $O/replay2_$n.log 2>&1
  echo "== replay, unseen logs, $n: rms at 0.05 0.1 0.25 0.5 s"; awk "/^test delay/{p=1;next} /frozen/{p=0} p" $O/replay2_$n.log | grep -E "encoders|knee|pelvis|gyro" | cut -c1-60
done
