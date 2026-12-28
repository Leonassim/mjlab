#!/usr/bin/env bash
# sway.sh [out folder]: robot standing, policy not armed, targets frozen, one push after 30 s: how the drive settings damp the sway (simulation of the hand pushes of the robot test).
# Sets: A = drives of today, B = softer gains (KP3 hips/knee/ankle 67/35/26, KI2 0.02 Hz), C = 52/13/19 + speed of the target to the drives (75/98/100 %). Directions 0 (forward), 90 (left), 180 (back); pushes of 0.03 and 0.06 m/s.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; source ~/ff_drive/robot_env.sh; export R=$PWD O=$(realpath -m "${1:-logs/verify/sway}"); mkdir -p "$O"
export PATH=$HOME/ff_drive/shim:$PATH RHPS1_LEG_ARMATURE=0.03 RLQP_BOXES="20 20.5 20 20.5 0.01" RLQP_BENCH_POLICY_INDEX=${SLOT:-1} RLQP_BENCH_AUTO_ARM=1000 MC_MUJOCO_RHPS1_CHEST_COM_X=-0.037
for kv in K_KNEE=8600 C_KNEE=8 K_HIP=7000 C_HIP=30 DRIVE_ROT=KNEE DRIVE_SCALE=0.70; do k=MC_MUJOCO_RHPS1_${kv%%=*}; export "$k=${!k:-${kv#*=}}"; done
one() { g=$1 d=$2 v=$3; M=MC_MUJOCO_RHPS1; case $g in
    B) export ${M}_KP3_CROTCH=67 ${M}_KI_CROTCH=0.02 ${M}_KP3_KNEE=35 ${M}_KI_KNEE=0.02 ${M}_KP3_ANKLE=26 ${M}_KI_ANKLE=0.02 ;;
    C) export ${M}_KP3_CROTCH=52 ${M}_KI_CROTCH=0.02 ${M}_KP3_KNEE=13 ${M}_KI_KNEE=0.02 ${M}_KP3_ANKLE=19 ${M}_KI_ANKLE=0.02 ${M}_VFF_CROTCH=0.75 ${M}_VFF_KNEE=0.98 ${M}_VFF_ANKLE=1.0 ${M}_VFF_HOLD=1 ${M}_VFF_HZ=40 ;; esac
  export MC_MUJOCO_RHPS1_PUSH="$v 30 1000 $d"; W=$(mktemp -d "$R/logs/verify/sway.XXXXXX"); mkdir "$W"/{tmp,u,log}; U=$HOME/.config/mc_rtc/mc_mujoco; cp -a "$U"/. "$W/u/"; rm -f "$W"/u/mc_mujoco.yaml "$W"/u/rhps1_stairs.*
  bwrap --dev-bind / / --bind "$W/tmp" /tmp --tmpfs /dev/shm --bind "$W/u" "$U" --bind "$W/log" "$HOME/logs/mc_rtc" --unshare-net --unshare-pid --proc /proc --die-with-parent \
    timeout -s INT -k 5 ${WALL:-58} bash ~/src/rl_controller/scripts/mc_mujoco_stairs.sh 0.01 0.27 -- --sync --without-visualization --without-mc-rtc-gui > "$W/out" 2>&1
  f=$(ls "$W"/log/mc-control-NewRLQPController-2*.bin 2>/dev/null | tail -1); if [ -n "$f" ]; then .venv/bin/python scripts/verify/sway.py "$f" "$g" "$d" "$v" 30; mv "$f" "$O/${g}_${d}_$v.bin"; else echo "SWAY $g $d $v no log: $(tail -1 "$W/out")"; fi; rm -rf "${W:?}"; }
export -f one; for g in ${SETS:-A B C}; do for d in ${DIRS:-0 90 180}; do for v in ${DVS:-0.03 0.06}; do echo "$g $d $v"; done; done; done | xargs -P ${P:-6} -L1 bash -c 'one "$@"' _ | sort
