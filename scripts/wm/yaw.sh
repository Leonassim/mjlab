#!/usr/bin/env bash
# yaw.sh: hip yaw as the drive cascade (KI 45 Hz) or as a kinematic motor behind its spring, in the plant of knee.sh. Replay on unseen logs.
cd ~/mjlab-rhps1; O=logs/wm/out; K="RHPS1_DRIVE_ROTOR=1 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 WMKNEE=8600 RHPS1_PHYS_DT=0.0025"
for c in "cascade RHPS1_DRIVE_ROT=CROTCH_Y,KNEE" "kinematic RHPS1_DRIVE_ROT=KNEE" "old X=1"; do set -- $c
  V="$K $2"; [ $1 = old ] && V="RHPS1_PHYS_DT=0.0025"
  env OMP_NUM_THREADS=3 $V bash scripts/wm/run.sh replay.py 150 10 100 > $O/yaw_$1.log 2>&1
  echo "== $1"; for w in fit test; do echo "$w: $(awk "/^$w delay/{p=1;next} /frozen/{p=0} p" $O/yaw_$1.log | grep -E "encoders|hipYR|knee|pelvis|gyro" | sed -E 's/deg\(\/s\)//' | tr -s ' ' | tr '\n' '|')"; done; done
env TAG=_final RHPS1_DRIVE_ROT=KNEE $K OMP_NUM_THREADS=3 bash scripts/wm/run.sh impact.py 160 10 > $O/impact_final.log 2>&1 || grep Error $O/impact_final.log
.venv/bin/python scripts/wm/impact_sum.py | grep -E "peak|ROBOT|final|rotorknee" | cut -c1-200
