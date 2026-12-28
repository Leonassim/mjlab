#!/usr/bin/env bash
# speed.sh <policy.onnx> <label> ["0.12 0.16 0.20 0.24"]: the walk forward at several speeds asked, for a policy that receives the speed itself (command_range in the controller).
# mc_mujoco as in sim.sh walk (new drive gains, measured strength, soft hips), 2 starts per speed, 20 s of walk each, real time, 8 at a time. One gait.py line per walk.
# RANGE: units x, y, yaw, then lowest share and highest shares forward, back, side, yaw. STEP: step of the drive mode (sim.sh). CTL: folder with the controller to test. KEEP: folder for the logs.
source ~/ff_drive/robot_env.sh; cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export P=$(realpath "$1") L=$2 R=$PWD RANGE=${RANGE:-0.12 0.12 0.3 0.6 2.0 1.3 1.3 1.3} STEP=${STEP:-100} CTL=${CTL:-} KEEP=${KEEP:-}
one() { v=$1 t=$2; W=$(mktemp -d "$R/logs/verify/speed.XXXXXX"); mkdir "$W"/{tmp,u,log}; U=$HOME/.config/mc_rtc/mc_mujoco; cp -a "$U"/. "$W/u/"; rm -f "$W"/u/mc_mujoco.yaml "$W"/u/rhps1_stairs.*; I=$HOME/install/lib; B=()
  [ -n "$CTL" ] && B=(--ro-bind "$CTL/libNewRLQPController.so" "$I/libNewRLQPController.so" --ro-bind "$CTL/NewRLQPController_controller.so" "$I/mc_controller/NewRLQPController_controller.so"
    --ro-bind "$CTL/NewRLQPController_Initial.so" "$I/mc_controller/NewRLQPController/states/NewRLQPController_Initial.so")
  export RLQP_BENCH_COMMAND_RANGE=$RANGE RLQP_BENCH_AUTO_ARM=2 RLQP_BENCH_VEL_START_S=$t RLQP_BENCH_VEL_SEQ="20 $v 0 0; 4 0 0 0"
  bwrap --dev-bind / / "${B[@]}" --bind "$W/tmp" /tmp --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent \
    timeout -s INT -k 5 38 bash scripts/sim.sh walk "$STEP" "$P" -- --without-visualization --without-mc-rtc-gui > "$W/out" 2>&1
  f=$(ls "$W"/log/mc-control-NewRLQPController-2*.bin 2>/dev/null | tail -1)
  if [ -n "$f" ]; then .venv/bin/python scripts/verify/gait.py "$f" "${L}_v${v}_$t" 2>&1 | tail -${LINES_:-1}; [ -n "$KEEP" ] && mv "$f" "$KEEP/${L}_v${v}_$t.bin"; else echo "NOLOG $v $t: $(tail -1 "$W/out")"; fi; rm -rf "${W:?}"; }
export -f one; for v in ${3:-0.12 0.16 0.20 0.24}; do for t in 3.0 3.5; do echo "$v $t"; done; done | xargs -P 8 -L1 bash -c 'one "$@"' _ | sort
