#!/usr/bin/env bash
# sbx.sh <command...>: one mc_mujoco bench in its own sandbox (as stairctl.sh), so several run together. Installed controller, slot 1, except its
#   speed guard: the robot's own limit per joint instead of 4 rad/s, which would cut a livelier policy before it is judged.
bash "$HOME/mjlab-rhps1/scripts/tools/memgate.sh"
U=$HOME/.config/mc_rtc/mc_mujoco; C=$HOME/install/lib/mc_controller/etc/NewRLQPController.yaml; W=$(mktemp -d "$HOME/mjlab-rhps1/logs/stairs_runs/cell.XXXXXX"); mkdir "$W"/{tmp,u,runs,log}
cp -a "$U/." "$W/u/" 2>/dev/null; rm -f "$W/u/mc_mujoco.yaml" "$W"/u/rhps1_stairs.*
awk '/^ *runaway_disarm_vel:/ && ++n==2 { sub(/4\.0/, "16.0"); print; sub(/vel: 16\.0/, "ratio: 1.0") } { print }' "$C" > "$W/ctl.yaml"
[ -z "${WAIKO:-}" ] || awk -v a="${WAIKO%,*}" -v b="${WAIKO#*,}" '{ print } /imuSensor: Accelerometer/ { printf "      filterGains: {initAlpha: %s, finalAlpha: %s, initBeta: %s, finalBeta: %s, initGamma: 1, finalGamma: 1, initRho: 2, finalRho: 1, initMu: 1, finalMu: 1}\n", a, a, b, b }' "$W/ctl.yaml" > "$W/c2" && [ -z "${WAIKO:-}" ] || mv "$W/c2" "$W/ctl.yaml"  # WAIKO=alpha,beta: gains of the speed estimator (robot: 4,4)
RHPS1_RUNS=$W/runs bwrap --dev-bind / / --ro-bind "$W/ctl.yaml" "$C" --bind "$W/tmp" /tmp --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent "$@"
rm -rf "${W:?}"
