#!/usr/bin/env bash
# walkbench.sh <onnx|slot> <label> [out.txt]: flat-walk bench in mc_mujoco (tardis CPU), one WALK line (walk_metrics.py).
#   rest 5 s, forward 0.15 then 0.3, back, left, right, yaw +-, rest; real CoM, drives, 30 ms delay, 50 Hz unless
#   RLQP_BENCH_POLICY_STEP is set (0.005 for a 200 Hz policy). <slot>: an installed slot number instead of an ONNX.
#   BASE_SLOT: the controller block an ONNX runs in (default 1, the flat walker: obs format, scales). Extra plant settings pass through the environment (MC_MUJOCO_RHPS1_*, RLQP_BENCH_DELAY_MS).
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P=$1; LAB=$2; OUT=${3:-}
export MC_MUJOCO_RHPS1_CHEST_COM_X=${MC_MUJOCO_RHPS1_CHEST_COM_X:--0.037} RLQP_BOXES="20 20.5 20 20.5 0.01"
SEQ=${WALK_SEQ:-"5 0 0 0; 8 0.15 0 0; 6 0.3 0 0; 4 0 0 0; 6 -0.15 0 0; 3 0 0 0; 6 0 0.12 0; 6 0 -0.12 0; 3 0 0 0; 5 0 0 0.3; 5 0 0 -0.3; 6 0 0 0"}  # WALK_SEQ, WALK_T: another schedule (s vx vy wz; ...) and its length
if [[ $P =~ ^[0-9]+$ ]]; then X=(RLQP_BENCH_POLICY_INDEX=$P)
else X=(RLQP_BENCH_POLICY_INDEX=${BASE_SLOT:-1} RLQP_BENCH_POLICY_PATH=$P RLQP_BENCH_POLICY_STEP=${RLQP_BENCH_POLICY_STEP:-0.02}); fi
for _ in $(seq 60); do
  L=$(cd "$S" && env "${X[@]}" RLQP_BENCH_VEL_SEQ="$SEQ" VST=${VST:-2.0} bash headless.sh 0 0 ${WALK_T:-70} 2>&1 | tail -1)
  [ -f "$L" ] && break; grep -q "loading shared libraries" "${RHPS1_RUNS:-$S/../../logs/stairs_runs}/headless.log" 2>/dev/null && break; sleep 20
done
[ -f "$L" ] || { echo "WALK $LAB: no log"; exit 1; }
R=$("$S/../../.venv/bin/python" "$S/walk_metrics.py" "$L" "$LAB" 2>&1 | grep "^WALK")
echo "$R"; [ -n "$OUT" ] && echo "$R" >> "$OUT"
[ -n "${KEEP_LOGS:-}" ] && mv "$L" "$KEEP_LOGS/$LAB.bin" || rm -f "$L"
