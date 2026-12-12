#!/usr/bin/env bash
# multibench.sh <onnx|slot> <label>: walkbench.sh from five command start times (the bench is deterministic: one start is
# one sample), then three under 0.2 m/s pushes. WALK lines in multi.txt, labels <label>~<start> and <label>~<start>p.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$S/../../logs/stairs_runs"
for v in 2.0 2.13 2.27 2.41 2.55; do VST=$v bash "$S/walkbench.sh" "$1" "$2~$v" "$R/multi.txt"; done
for v in 2.0 2.27 2.55; do MC_MUJOCO_RHPS1_PUSH="0.2 8 2.5" VST=$v bash "$S/walkbench.sh" "$1" "$2~${v}p" "$R/multi.txt"; done
