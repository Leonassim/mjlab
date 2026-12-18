#!/usr/bin/env bash
# angbench.sh <onnx> <label>: does the policy turn to face the stairs? mc_mujoco runs from RLQP_STAIRS_GAP 1.0 / 2.0 m
# at RLQP_STAIRS_YAW_DEG -30 / +30 (training: YAW_SPAWN 30, GAP 0.3-2.0), HS risers, forward command only.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ -s "$1" ] || { echo "ANGBENCH $2: no ONNX at $1"; exit 1; }
export RLQP_BENCH_POLICY_PATH=$1 RLQP_BENCH_POLICY_STEP=${RLQP_BENCH_POLICY_STEP:-0.02}
for G in ${GAPS:-1.0 2.0}; do for Y in ${YAWS:--30 30}; do LOGS=()
  for H in ${HS:-0.05 0.10}; do
    L=$(RLQP_STAIRS_GAP=$G RLQP_STAIRS_YAW_DEG=$Y bash "$S/headless.sh" $H 0.15 ${DUR:-45} 2>/dev/null | tail -1); LOGS+=("$L")
  [ -f "$L" ] && SF_H=$H RLQP_STAIRS_GAP=${G:-${RLQP_STAIRS_GAP:-0.30}} RLQP_STAIRS_YAW_DEG=${Y:-${RLQP_STAIRS_YAW_DEG:-0}} "$REPO/.venv/bin/python" "$S/stairfoot.py" "$L" "$2 h $H" 2>/dev/null | tail -1
  done
  (cd /tmp && RLQP_STAIRS_GAP=$G RLQP_STAIRS_YAW_DEG=$Y timeout 1800 python3 "$S/relsum.py" "$2 gap $G yaw $Y" "${LOGS[@]}")
  [ -n "${KEEP_LOGS:-}" ] && echo "LOGS ${LOGS[*]}" || rm -f "${LOGS[@]}"
done; done
