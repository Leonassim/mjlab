#!/usr/bin/env bash
# sim.sh: mc_mujoco with its window, to try by hand what the robot is about to do. Same robot as the benches: measured drives (0.70 of nominal), flexible knee and hips, 10 ms of delay.
#   sim.sh walk [step] [policy.onnx]   the new walk (slot 3) with the new drive gains; it receives the speed asked, 0.07 to 0.24 m/s forward, 0.16 backward and sideways.
#                                      step: share of the speed sent to the drives, 0 25 50 75 100 (default), or "today" for the gains the robot has now
#   sim.sh robot [step]                the walk the robot has now (slot 1); step as above, default "today"
#   sim.sh camera [distance, cm] [height, cm]   the installed policies and the gains of today, a 40 x 40 cm block this far from the toes (default 60, 6.5) and the simulated camera
# What follows "--" goes to mc_mujoco. Close the window to stop.
set -eu
W=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); A=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do A+=("$1"); shift; done; [ "${1:-}" = -- ] && shift
mode=${A[0]:-}; [ "$mode" != speed ] || mode=walk  # its name before 2026-12-29
[ "$mode" = walk ] || [ "$mode" = robot ] || [ "$mode" = camera ] || { sed -n '2,7s/^# *//p' "$0"; exit 1; }
if pgrep -x mc_mujoco -u "$USER" --ns $$ --nslist pid > /dev/null; then echo "sim.sh: a simulation is already open, close it first"; exit 1; fi
set +u; source "$HOME/ff_drive/robot_env.sh"; set -u
M=MC_MUJOCO_RHPS1
export PATH=$HOME/ff_drive/shim:$PATH RHPS1_LEG_ARMATURE=0.03 ${M}_K_KNEE=8600 ${M}_C_KNEE=8 ${M}_K_HIP=7000 ${M}_C_HIP=30 ${M}_DRIVE_ROT=KNEE ${M}_DRIVE_SCALE=0.70 ${M}_CHEST_COM_X=-0.037
export RLQP_BENCH_DELAY_MS=10 RLQP_BENCH_POSTURE_K=1000
if [ "$mode" != camera ]; then
  export RLQP_BENCH_POLICY_INDEX=1 RLQP_BENCH_POLICY_STEP=0.02 RLQP_BOXES="20 20.5 20 20.5 0.01"; s=today
  if [ "$mode" = walk ]; then
    s=100; export RLQP_BENCH_POLICY_INDEX=3  # as installed; another policy of the same training only replaces its file
    if [ -n "${A[2]:-}" ]; then [ -f "${A[2]}" ] || { echo "no policy: ${A[2]}"; exit 1; }; export RLQP_BENCH_POLICY_PATH=$(realpath "${A[2]}"); fi
    [ -z "${RANGE:-}" ] || export RLQP_BENCH_COMMAND_RANGE=$RANGE  # units of the training, then lowest share, highest forward, back, side, yaw
  fi
  s=${A[1]:-$s}
  case $s in today) ;; 0|25|50|75|100)
    export ${M}_KP3_CROTCH=52 ${M}_KI_CROTCH=0.02 ${M}_KP3_KNEE=13 ${M}_KI_KNEE=0.02 ${M}_KP3_ANKLE=19 ${M}_KI_ANKLE=0.02
    if [ "$s" != 0 ]; then f() { python3 -c "print($1 * $s / 100)"; }; export ${M}_VFF_CROTCH=$(f .75) ${M}_VFF_KNEE=$(f .98) ${M}_VFF_ANKLE=$(f 1.0) ${M}_VFF_HOLD=1 ${M}_VFF_HZ=40
      [ -z "${VFF_IOB:-}" ] || export ${M}_VFF_IOB=1 ${M}_VFF_HOLD=0; fi ;;  # VFF_IOB=1: the speed computed by the file of the robot's IOB
    *) echo "step: today, 0, 25, 50, 75 or 100"; exit 1 ;; esac
  echo "sim.sh: $([ "$mode" = robot ] && echo walk of the robot || echo new walk), drives: $s$([ "$s" = today ] || echo ' % of the speed, new gains')"
else
  d=${A[1]:-60} h=${A[2]:-6.5}; export RLQP_VISION=1 RLQP_BENCH_POLICY_INDEX=0  # as on the robot: slot 0 until the vision is ticked
  RLQP_BOXES=$(python3 -c "x = .108 + $d / 100; print(round(x, 3), round(x + .4, 3), -.2, .2, $h / 100)"); export RLQP_BOXES
  echo "sim.sh: block of $h cm, $d cm from the toes, simulated camera. Tick NewRLQPController > Vision BEFORE arming: until then the robot has slot 0, which does not see the block"
fi
[ -z "${OVR:-}" ] || export ${OVR?}  # OVR="NAME=value NAME=value": last word on any setting above
exec "$HOME/src/rl_controller/scripts/mc_mujoco_stairs.sh" 0.04 0.27 -- --sync "$@"  # --sync: real time, or it runs 3 times faster and the simulated camera is late
