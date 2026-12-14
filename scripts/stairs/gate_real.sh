#!/usr/bin/env bash
# gate_real.sh <onnx|slot> <label>: walkbench on the plant that matches slot 28 on the robot (docs/data/hip_cal_2026-12-14.txt): soft hips, 10 ms
# delay, posture K 1000 (RLQP_BENCH_POSTURE_K). REAL + WALK + TRANS lines, then 3 runs of small pushes (PUSH, default 0.15 m/s).
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$S/../../logs/stairs_runs"; PY="$S/../../.venv/bin/python"
export MC_MUJOCO_RHPS1_K_HIP=${MC_MUJOCO_RHPS1_K_HIP:-7000} MC_MUJOCO_RHPS1_C_HIP=${MC_MUJOCO_RHPS1_C_HIP:-30}
export RLQP_BENCH_DELAY_MS=${RLQP_BENCH_DELAY_MS:-10} RLQP_BENCH_POSTURE_K=${RLQP_BENCH_POSTURE_K:-1000} RLQP_BENCH_POLICY_STEP=${RLQP_BENCH_POLICY_STEP:-0.005}
{
  W=$(KEEP_LOGS=$R bash "$S/walkbench.sh" "$1" "$2" < /dev/null)
  CUDA_VISIBLE_DEVICES= "$PY" "$S/real_metrics.py" "$R/$2.bin" "$2"
  echo "$W"; "$PY" "$S/transition.py" "$R/$2.bin" "$2"; rm -f "$R/$2.bin"
  for tp in "8.0 2.5" "9.2 2.45" "10.1 2.6"; do
    MC_MUJOCO_RHPS1_PUSH="${PUSH:-0.15} $tp" bash "$S/walkbench.sh" "$1" "$2+push" < /dev/null | cut -c1-70
  done
} 2>&1 | grep -E "^(REAL|WALK|TRANS|Trace|.*Error)" | tee -a "$R/gate_real.txt"
