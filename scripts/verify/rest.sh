#!/usr/bin/env bash
# rest.sh <policy.onnx> <label> ["NAME=value ..." per case, "-" = none]: does the robot stay still after a walk? 6 s of walk (VEL="0.20 0 0"), then 14 s without command, one mc_mujoco per case, 8 at a time.
# CTL: folder with the controller to test. Prints per case the speed of the leg joints and of the trunk in the first and in the last 4 s of the rest, and the frequency where the trunk pitches. PASS: legs at most 0.5 deg/s.
source ~/ff_drive/robot_env.sh; cd "$(dirname "${BASH_SOURCE[0]}")/../.."; export P=$(realpath "$1") L=$2 R=$PWD VEL=${VEL:-0.20 0 0} RANGE=${RANGE:-0.12 0.12 0.3 0.6 2.0 1.3 1.3 1.3} STEP=${STEP:-100} KEEP=${KEEP:-} CTL=${CTL:-}; shift 2
one() { W=$(mktemp -d "$R/logs/verify/rest.XXXXXX"); mkdir "$W"/{tmp,u,log}; U=$HOME/.config/mc_rtc/mc_mujoco; cp -a "$U"/. "$W/u/"; rm -f "$W"/u/mc_mujoco.yaml "$W"/u/rhps1_stairs.*
  I=$HOME/install/lib; B=(); [ -n "$CTL" ] && B=(--ro-bind "$CTL/libNewRLQPController.so" "$I/libNewRLQPController.so" --ro-bind "$CTL/NewRLQPController_controller.so" "$I/mc_controller/NewRLQPController_controller.so"
    --ro-bind "$CTL/NewRLQPController_Initial.so" "$I/mc_controller/NewRLQPController/states/NewRLQPController_Initial.so")
  Y=$HOME/install/lib/mc_controller/etc/NewRLQPController.yaml; g=$(sed -nE 's/.*WAIKO=([0-9.]+),([0-9.]+).*/\1 \2/p' <<< "$1")  # WAIKO=alpha,beta: gains of the estimator
  [ -n "$g" ] && { awk -v g="$g" '{ print } /imuSensor: Accelerometer/ { split(g, a, " "); printf "      filterGains: {initAlpha: %s, finalAlpha: %s, initBeta: %s, finalBeta: %s, initGamma: 1, finalGamma: 1, initRho: 2, finalRho: 1, initMu: 1, finalMu: 1}\n", a[1], a[1], a[2], a[2] }' "$Y" > "$W/ctl.yaml"; B+=(--ro-bind "$W/ctl.yaml" "$Y"); }
  [ "$1" = - ] && export OVR= || export OVR=$1
  export RLQP_BENCH_COMMAND_RANGE=$RANGE RLQP_BENCH_AUTO_ARM=2 RLQP_BENCH_VEL_START_S=3 RLQP_BENCH_VEL_SEQ="6 $VEL; 14 0 0 0"
  bwrap --dev-bind / / "${B[@]}" --bind "$W/tmp" /tmp --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent \
    timeout -s INT -k 5 38 bash scripts/sim.sh speed "$STEP" "$P" -- --without-visualization --without-mc-rtc-gui > "$W/out" 2>&1
  f=$(ls "$W"/log/mc-control-NewRLQPController-2*.bin 2>/dev/null | tail -1)
  if [ -n "$f" ]; then echo "REST $L [$1] $(/usr/bin/python3 scripts/verify/rest.py "$f" 2>&1 | tail -1)"; [ -n "$KEEP" ] && mv "$f" "$KEEP/${L}_$(tr -c 'A-Za-z0-9.\n' _ <<< "$1").bin"; else echo "NOLOG [$1]: $(tail -1 "$W/out")"; fi; rm -rf "${W:?}"; }
export -f one; printf '%s\0' "${@:--}" | xargs -0 -P 8 -n 1 bash -c 'one "$1"' _ | sort
