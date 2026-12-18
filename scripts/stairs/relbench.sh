#!/usr/bin/env bash
# relbench.sh <onnx> <label>: 12 mc_mujoco runs (HS 4/5/6 cm x VSTS start 2/3/4/5 s), forward to the end, one summary line;
# the mc_rtc logs are deleted afterwards unless KEEP_LOGS=1.
# 50 Hz policies need RLQP_BENCH_POLICY_STEP=0.02 (default here); 200 Hz ones RLQP_BENCH_POLICY_STEP=0.005.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ -s "$1" ] || { echo "RELBENCH $2: no ONNX at $1"; exit 1; }
export RLQP_BENCH_POLICY_PATH=$1 RLQP_BENCH_POLICY_STEP=${RLQP_BENCH_POLICY_STEP:-0.02}; LOGS=()
for H in ${HS:-0.04 0.05 0.06}; do for V in ${VSTS:-2.0 3.0 4.0 5.0}; do
  L=$(VST=$V bash "$S/headless.sh" $H 0.15 ${DUR:-25} 2>/dev/null | tail -1); LOGS+=("$L")
  [ -f "$L" ] && SF_H=$H RLQP_STAIRS_GAP=${G:-${RLQP_STAIRS_GAP:-0.30}} RLQP_STAIRS_YAW_DEG=${Y:-${RLQP_STAIRS_YAW_DEG:-0}} "$REPO/.venv/bin/python" "$S/stairfoot.py" "$L" "$2 h $H" 2>/dev/null | tail -1
done; done
cd /tmp && timeout 1800 python3 "$S/relsum.py" "$2" "${LOGS[@]}"
# ~100 MB per run and nothing else reads them: 298 GB had piled up by 2026-11-17. KEEP_LOGS=1 keeps them.
[ -n "${KEEP_LOGS:-}" ] && echo "LOGS ${LOGS[*]}" || rm -f "${LOGS[@]}"
