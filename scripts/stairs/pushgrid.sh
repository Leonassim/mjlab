#!/usr/bin/env bash
# pushgrid.sh <onnx|slot> <label> [dv, default 0.3]: walkbench.sh under 8 push schedules (first push, period), in pushgrid.txt.
# One schedule with 8 starts is not 8 samples: wkvlz_60000 fell 8 times on 2 pushes. Compare with pushgrid.py, in falls per push.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$S/../../logs/stairs_runs"; dv=${3:-0.3}
while read -r t p; do
  MC_MUJOCO_RHPS1_PUSH="$dv $t $p" bash "$S/walkbench.sh" "$1" "$2@$dv~$t~$p" "$R/pushgrid.txt" < /dev/null
done <<< "8.0 2.50
8.3 2.65
8.6 2.35
8.9 2.80
9.2 2.45
9.5 2.70
9.8 2.40
10.1 2.60"
