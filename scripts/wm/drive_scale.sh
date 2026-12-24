#!/usr/bin/env bash
# drive_scale.sh: how strong are the hip, ankle and knee drives really? Scale on their nominal gains and current limits: 0.53 (from the October rocking), 0.70 (drive amps
# are peak, not rms: RHPS1_gains, 2026-12-24), and 0.35 / 1.0 to see whether the logs can tell. Current plant, 5 ms: 160 real landings, then the 0.5 s replay on unseen logs.
cd ~/mjlab-rhps1; O=logs/wm/out; mkdir -p $O; B="RHPS1_WARP_ACT=0 RHPS1_DRIVE_ROT=KNEE RHPS1_DRIVE_ROTOR=1 RHPS1_LINK_ARMATURE=0.03 RHPS1_SERIES_K_KNEE=8600,8600 RHPS1_SERIES_DAMP_KNEE=0.02,0.02 RHPS1_PHYS_DT=0.005 OMP_NUM_THREADS=3"
one() { env $B WMSCALE=$1,$1 TAG=_scale$1 bash scripts/wm/run.sh impact.py 160 10 > $O/impact_0.005_scale$1.log 2>&1
  env $B WMSCALE=$1,$1 bash scripts/wm/run.sh replay.py 150 10 100 > $O/replay_scale$1.log 2>&1; }
for x in 0.35 0.53 0.70 1.0; do one $x & done; wait
for x in 0.35 0.53 0.70 1.0; do echo "== scale $x"; grep -iE "Error" $O/impact_0.005_scale$x.log $O/replay_scale$x.log | tail -2; tail -4 $O/impact_0.005_scale$x.log | cut -c1-260
  awk "/^test delay/{p=1;next} /frozen/{p=0} p" $O/replay_scale$x.log | grep -E "encoders|knee|ankle|hip|crotch|pelvis|gyro" | cut -c1-200; done
