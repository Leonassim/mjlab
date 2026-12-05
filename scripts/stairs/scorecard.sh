#!/usr/bin/env bash
# scorecard.sh <onnx> <label> <out.txt>: the plan's bench of one checkpoint (docs/coordination/plan.md), all in
# mc_mujoco with the real CoM, drives and springs, 50 Hz policy; ~23 runs, ~35 min. Appends to <out.txt>:
#   RELBENCH <label>_com   12 runs 2-4 cm, 60 s (no-fall, platform, down)
#   QUALITY  <label>       q_audit + footholds over those 12 logs
#   RELBENCH <label>_hi    6 runs 5-6 cm, 60 s
#   RELBENCH <label>_offp / _offm   2 runs each at 4 cm, stairs declared 3 cm too far / too close (wrong map)
#   RELBENCH <label>_off1p / _off1m 2 runs each at 5-6 cm, map 1 cm off (the target uncertainty)
#   OMNI     <label>       flat: side +-, yaw +-, back, then stop
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX=$1; LAB=$2; OUT=$3
export MC_MUJOCO_RHPS1_CHEST_COM_X=-0.037 RLQP_BENCH_POLICY_STEP=0.02
R=$(KEEP_LOGS=1 DUR=60 HS="0.02 0.03 0.04" bash "$S/relbench.sh" "$ONNX" ${LAB}_com 2>&1)
echo "$R" | grep RELBENCH >> "$OUT"
read -ra LG <<< "$(echo "$R" | grep '^LOGS ' | cut -c6-)"
ARGS=(); i=0
for H in 0.02 0.03 0.04; do for _ in 1 2 3 4; do [ -f "${LG[$i]}" ] && ARGS+=("$H:${LG[$i]}"); i=$((i + 1)); done; done
/home/lmoussafir/mjlab-rhps1/.venv/bin/python "$S/quality_sum.py" "$LAB" "${ARGS[@]}" >> "$OUT"
rm -f "${LG[@]}"
DUR=60 HS="0.05 0.06" VSTS="2.0 3.0 4.0" bash "$S/relbench.sh" "$ONNX" ${LAB}_hi 2>&1 | grep RELBENCH >> "$OUT"
RLQP_STAIRS_DX=0.03 DUR=60 HS=0.04 VSTS="2.0 3.0" bash "$S/relbench.sh" "$ONNX" ${LAB}_offp 2>&1 | grep RELBENCH >> "$OUT"
RLQP_STAIRS_DX=-0.03 DUR=60 HS=0.04 VSTS="2.0 3.0" bash "$S/relbench.sh" "$ONNX" ${LAB}_offm 2>&1 | grep RELBENCH >> "$OUT"
RLQP_STAIRS_DX=0.01 DUR=60 HS="0.05 0.06" VSTS="2.0" bash "$S/relbench.sh" "$ONNX" ${LAB}_off1p 2>&1 | grep RELBENCH >> "$OUT"
RLQP_STAIRS_DX=-0.01 DUR=60 HS="0.05 0.06" VSTS="2.0" bash "$S/relbench.sh" "$ONNX" ${LAB}_off1m 2>&1 | grep RELBENCH >> "$OUT"
L=$(cd "$S" && RLQP_BENCH_VEL_SEQ="4 0 0.15 0; 4 0 -0.15 0; 4 0 0 0.3; 4 0 0 -0.3; 4 -0.15 0 0; 5 0 0 0" \
    RLQP_BENCH_POLICY_PATH=$ONNX VST=2.0 bash headless.sh 0.002 0 32 2>/dev/null | tail -1)
[ -f "$L" ] && echo "OMNI $(/home/lmoussafir/mjlab-rhps1/.venv/bin/python "$S/mcm_omni.py" "$L" "$LAB")" >> "$OUT" && rm -f "$L"
