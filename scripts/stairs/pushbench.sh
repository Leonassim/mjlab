#!/usr/bin/env bash
# pushbench.sh <onnx|slot> <label> [dv list, default "0.2 0.3 0.4"]: walkbench.sh under pushes (MC_MUJOCO_RHPS1_PUSH,
# a horizontal pelvis velocity jump every 2.5 s from 8 s, 8 directions in turn). One WALK line per dv, in push.txt.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$S/../../logs/stairs_runs"
for dv in ${3:-0.2 0.3 0.4}; do
  MC_MUJOCO_RHPS1_PUSH="$dv 8 2.5" bash "$S/walkbench.sh" "$1" "$2@$dv" "$R/push.txt"
done
