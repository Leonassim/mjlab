#!/usr/bin/env bash
# headless.sh <h> <vx> <secs> [tread]: stairs slot (22) in mc_mujoco without GUI, auto-armed at 3 s, command vx from VST s
# after arming (default 2). Prints the mc_rtc log path. RLQP_BENCH_POLICY_PATH / RLQP_BENCH_POLICY_STEP pass through.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# One simulator and one robot for every bench: the corrected mc_mujoco of ~/ff_drive (rotors on the motor side, flexible knee and hips, speed of the target to the drives, drives at 0.70 of nominal).
# The installed one (2026-12-14) ignores the speed and the knee gains without a word: the block benches ran it until 2026-12-28 and rejected good policies.
export PATH=$HOME/ff_drive/shim:$PATH RHPS1_LEG_ARMATURE=${RHPS1_LEG_ARMATURE:-0.03}
for kv in K_KNEE=8600 C_KNEE=8 K_HIP=7000 C_HIP=30 DRIVE_ROT=KNEE DRIVE_SCALE=0.70; do k=MC_MUJOCO_RHPS1_${kv%%=*}; export "$k=${!k:-${kv#*=}}"; done
[ -x "$HOME/ff_drive/build/src/mc_mujoco" ] || { echo "corrected mc_mujoco missing (~/ff_drive/build/src)"; exit 3; }
exec 9> "$RUNS/headless.lock"; flock 9  # one bench at a time, concurrent scripts queue here
for _ in $(seq 60); do pgrep -x mc_mujoco >/dev/null || break; sleep 1; done  # previous run still closing
pgrep -x mc_mujoco >/dev/null && { echo "mc_mujoco already running: bench skipped"; exit 3; }
H=$1; VX=$2; SECS=$3; T=${4:-0.27}
export RLQP_BENCH_AUTO_ARM=3.0 RLQP_BENCH_VELOCITY="${BENCH_VEL:-$VX 0 0}" RLQP_BENCH_VEL_START_S=${VST:-2.0}  # BENCH_VEL="vx vy wz": other axes
touch "$RUNS/headless.start"
# timeout: the run ends even when the group kill below misses it (setsid may fork, then $! is not the group).
setsid timeout -k 10 $((SECS + 360)) "$RLC/scripts/mc_mujoco_stairs.sh" $H $T -- --sync --without-visualization --without-mc-rtc-gui > "$RUNS/headless.log" 2>&1 &
PGID=$!
for _ in $(seq 1 60); do
  sleep 5
  find ~/logs/mc_rtc -name "mc-control-NewRLQPController-2*.bin" -newer "$RUNS/headless.start" | grep -q . && break
  pgrep -x mc_mujoco >/dev/null || { echo "mc_mujoco died before init"; break; }
done
sleep "$SECS"
# BENCH_MINB: log bytes of a full run; on a loaded computer the simulation is slower than the clock, so wait for the rest (3 times SECS at most)
B=$(find ~/logs/mc_rtc -name "mc-control-NewRLQPController-2*.bin" -newer "$RUNS/headless.start" | sort | tail -1)
for _ in $(seq $((2 * SECS))); do [ -n "$B" ] && [ "$(stat -c %s "$B")" -lt "${BENCH_MINB:-0}" ] && kill -0 $PGID 2>/dev/null || break; sleep 1; done
kill -TERM -$PGID 2>/dev/null
for _ in $(seq 1 20); do kill -0 $PGID 2>/dev/null || break; sleep 1; done
kill -KILL -$PGID 2>/dev/null; sleep 1
find ~/logs/mc_rtc -name "mc-control-NewRLQPController-2*.bin" -newer "$RUNS/headless.start" | sort | tail -1
