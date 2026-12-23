#!/usr/bin/env bash
# knee.sh: the candidate plant of impact3.sh with the knee reducer's own stiffness (TwinSpin TS 050: 8600 N.m/rad) instead of a rigid one
cd ~/mjlab-rhps1; O=logs/wm/out; K="RHPS1_DRIVE_ROT=CROTCH_Y,KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 WMKNEE=8600"
for dt in 0.0025 0.001; do env TAG=_rotorknee RHPS1_PHYS_DT=$dt OMP_NUM_THREADS=3 $K bash scripts/wm/run.sh impact.py 160 10 > $O/impact_${dt}_rotorknee.log 2>&1 || grep Error $O/impact_${dt}_rotorknee.log | tail -1; done
.venv/bin/python scripts/wm/impact_sum.py | grep -E "peak|ROBOT|^(1|2.5) ms|^(1|2.5)_rotor(knee)? " | cut -c1-200
env RHPS1_PHYS_DT=0.0025 OMP_NUM_THREADS=3 $K bash scripts/wm/run.sh replay.py 150 10 100 > $O/replay_knee.log 2>&1
awk "/^test delay/{p=1;next} /frozen/{p=0} p" $O/replay_knee.log | grep -E "encoders|knee|pelvis|gyro" | cut -c1-60
