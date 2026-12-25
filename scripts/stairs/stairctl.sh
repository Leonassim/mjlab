#!/usr/bin/env bash
# stairctl.sh <label> <onnx> [slot=1] [heights]: 5 starts per height, realistic plant, J cells at a time (default 8).
# Each cell has its own sandbox (/tmp, /dev/shm, network, pids, mc_rtc logs, mc_mujoco user folder, bench lock): no clash
# with the GUI or each other. Publish the result: python -m mjlab.utils.training_doc <output file>.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export n=$1 o; o=$(realpath "$2"); export RLQP_BENCH_POLICY_INDEX=${3:-1}; H=${4:-0.04 0.06 0.08}
export RLQP_BENCH_DELAY_MS=10 RLQP_BENCH_POLICY_STEP=0.02 RLQP_BENCH_POSTURE_K=${K:-1000} MC_MUJOCO_RHPS1_K_HIP=7000 MC_MUJOCO_RHPS1_C_HIP=30 MC_MUJOCO_RHPS1_CHEST_MASS_ADD=5 MC_MUJOCO_RHPS1_CHEST_COM_X=-0.037 DUR=${DUR:-45}
cell() {
  local h=$1 gap=$2 yaw=$3 U=$HOME/.config/mc_rtc/mc_mujoco W r C
  W=$(mktemp -d "$PWD/logs/stairs_runs/cell.XXXXXX"); mkdir "$W/tmp" "$W/u" "$W/runs" "$W/log"
  cp -a "$U/." "$W/u/" 2>/dev/null; rm -f "$W/u/mc_mujoco.yaml" "$W"/u/rhps1_stairs.*
  C=$HOME/install/lib/mc_controller/etc/NewRLQPController.yaml  # slot 1 with the robot's own speed limits as guard, as in scripts/verify/sbx.sh
  awk '/^ *runaway_disarm_vel:/ && ++n==2 { sub(/4\.0/, "16.0"); print; sub(/vel: 16\.0/, "ratio: 1.0") } { print }' "$C" > "$W/ctl.yaml"
  r=$(RHPS1_RUNS="$W/runs" RLQP_STAIRS_GAP=$gap RLQP_STAIRS_YAW_DEG=$yaw HS=$h VSTS=2.0 bwrap --dev-bind / / --ro-bind "$W/ctl.yaml" "$C" --bind "$W/tmp" /tmp \
    --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent \
    bash scripts/stairs/relbench.sh "$o" x 2>&1 | tee "$W/out" |
    grep -E '^  20|^EDGE' | grep -oE 'landings [0-9]+|nosing [0-9]+|fall +(none|[0-9.]+)|max x [0-9.-]+|platform [01]|down [01]|rise [0-9.-]+ cm|offy [0-9.-]+ cm' | tr -s ' ' | tr '\n' ' ')
  echo "$n h$h gap$gap yaw$yaw: ${r:-NO RESULT ($W/out)}"
  [ -n "$r" ] && rm -rf "${W:?}"
}
export -f cell
DEF=$'0.30 0\n0.38 0\n0.46 0\n1.0 -30\n1.0 30'  # STARTS: other "gap yaw" lines
for h in $H; do while read -r g; do echo "$h $g"; done <<< "${STARTS:-$DEF}"; done |
  xargs -P "${J:-8}" -L1 bash -c 'cell "$@"' _
