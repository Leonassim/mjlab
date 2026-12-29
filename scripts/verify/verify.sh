#!/usr/bin/env bash
# verify.sh <policy.onnx | checkpoint tag | slot number> <ref|direct|speed> [label] [recipe]: the whole check of a walking policy in one command (tardis, CPU).
#   mc_mujoco with the robot's controller, corrected plant (docs/simulation/plant.md), 9 walks of 62 s: 10 and 20 ms of delay, stiff and soft hips, with
#   and without pushes. Then what the QP changed, where the feet landed, the lag per joint, and the table against the reference policies.
#   With a recipe (pn1, pn2...) and a tag: also 93 robots in mjlab, 20 s, at 2.5 and 5 ms. Flat walkers at 50 Hz, controller block of slot 1 (RL).
#   NO_LINVEL=1: policy without the base speed. HISTORY=1: 10 instants of every proprioceptive term (pn6). NO_SELFCOL=1: without the QP's self-collision limits (to split a cause, never as a verdict).
#   A slot number runs that slot exactly as it is installed (its own block of the yaml, nothing overridden).
#   One at a time (lock). Results in logs/verify/<date>-<label>; the logs of the last three walks without pushes stay in logs/verify/last.
V=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); W=$(cd "$V/../.." && pwd); S=$W/scripts/stairs; PY=$W/.venv/bin/python; cd "$W"; CK=${CKROOT:-$W/checkpoints/rhps1}
P=$1; M=${2:-ref}; L=${3:-$(basename "${1%.onnx}")}; RC=${4:-}; T= SL=; [[ $P =~ ^[0-9]$ ]] && { SL=$P; L=${3:-slot$P}; }; [ -n "$SL" ] || [ -f "$P" ] || { T=$P; P=$CK/$T/policy.onnx; }
[ -n "$SL" ] || [ -f "$P" ] || { echo "no policy: $P"; exit 1; }; case $M in ref|direct|speed) ;; *) echo "mode: ref, direct or speed"; exit 1;; esac
[ -x ~/ff_drive/build/src/mc_mujoco ] || { echo "mc_mujoco with the drive rotors is missing (~/ff_drive/build)"; exit 1; }
KEEP=$W/logs/verify/last; O=$W/logs/verify/$(date +%m%d-%H%M%S)-$L; mkdir -p "$O" "$KEEP"; [ -n "$SL" ] || P=$(realpath "$P"); exec 8> "$W/logs/verify/lock"; flock 8
[[ "${LD_LIBRARY_PATH:-}" == *"$HOME/install/lib"* ]] || source ~/ff_drive/robot_env.sh  # without it mc_mujoco finds no library
export PATH=$HOME/ff_drive/shim:$PATH MC_MUJOCO_RHPS1_K_KNEE=8600 MC_MUJOCO_RHPS1_C_KNEE=8 RHPS1_LEG_ARMATURE=0.03 MC_MUJOCO_RHPS1_DRIVE_ROT=KNEE MC_MUJOCO_RHPS1_C_HIP=30
export MC_MUJOCO_RHPS1_DRIVE_SCALE=${MC_MUJOCO_RHPS1_DRIVE_SCALE:-0.70}  # strength of the drives measured on the robot's logs
[ -n "$SL" ] || export BASE_SLOT=1 RLQP_BENCH_POSTURE_K=1000 RLQP_BENCH_POLICY_STEP=0.02; [ "$M" != ref ] && export RLQP_BENCH_PASSTHROUGH=1; [ "$M" = speed ] && export MC_MUJOCO_RHPS1_VFF=1
[ "${NO_LINVEL:-0}" = 1 ] && export RLQP_BENCH_NO_LINVEL=1; [ "${HISTORY:-0}" = 1 ] && export RLQP_BENCH_DEEP_HISTORY=1; [ "${NO_SELFCOL:-0}" = 1 ] && export RLQP_BENCH_NO_SELFCOL=1
walk() { export RLQP_BENCH_DELAY_MS=$1 MC_MUJOCO_RHPS1_K_HIP=$2; N=${L}_${M}_d$1_k$2; f=$O/$N$3.txt
  if [ -n "$4" ]; then MC_MUJOCO_RHPS1_PUSH="0.15 $4" bash "$V/sbx.sh" bash "$S/walkbench.sh" "$P" "$N+push" < /dev/null > "$f" 2>&1; return; fi
  KEEP_LOGS=$KEEP bash "$V/sbx.sh" bash "$S/walkbench.sh" "$P" "walk_d$1_k$2" < /dev/null 2>&1 | sed "s/^WALK [^:]*/WALK $N/" > "$f"
  b=$KEEP/walk_d$1_k$2.bin; { CUDA_VISIBLE_DEVICES= $PY "$S/real_metrics.py" "$b" "$N"; $PY "$V/lag.py" "$b" "$N"; $PY "$V/fall.py" "$b" "$N" "$M"; $PY "$V/symmetry.py" "$b" "$N"; } >> "$f" 2>&1; }
for c in "10 50000" "20 50000" "10 7000"; do walk $c "" "" & walk $c "_push1" "8.0 2.5" & walk $c "_push2" "10.1 2.6" & wait; done; cat "$O"/*.txt > "$O/all.log"
if [ -n "$RC" ] && [ -n "$T" ]; then  # the same policy in the training simulator
  R=logs/rsl_rl/rhps1_tracking/pdloc; mkdir -p $R; ln -sf "$(ls $CK/$T/model_*.pt | head -1)" $R/$T.pt
  for c in "2.5 0.0025 8" "5 0.005 4"; do set -- $c; GATE_ENV=$S/$RC.env THREADS=4 bash $S/probe.sh fielddiag.py pdloc $T.pt "mjlab_$1ms" -- LEVEL=0 SMOKE_N=96 SMOKE_T=20 SEED=3 RHPS1_STAIRS_SCAN_FIELD=0 RHPS1_STAIRS_SCAN_DX=0 \
    RHPS1_STAIRS_OBST_H=0.001,0.001 RHPS1_STAIRS_OBST_TILT_P=0 RHPS1_STAIRS_SAT_T0=0 RHPS1_STAIRS_OBST_SLOPE=0.02 RHPS1_SERIES_K_CROTCH_P=5800,8500 RHPS1_SERIES_K_CROTCH_R=5800,8500 \
    RHPS1_SERIES_DAMP_CROTCH_P=0.05,0.10 RHPS1_SERIES_DAMP_CROTCH_R=0.05,0.10 RHPS1_PHYS_DT=$2 RHPS1_DECIMATION=$3 RHPS1_STAIRS_AUTO_P0=1 > "$O/mjlab_$1.out" 2>&1 & done; wait
  grep -hE -A1 "^FIELDDIAG" "$O"/mjlab_*.out | sed -E 's/ \| last second.*//; s/ \| fall times.*//' >> "$O/all.log"
fi
$PY "$V/summary.py" "$O/all.log"; grep -hE "^(QP|FEET|FALL|FIELDDIAG)|loaded sole|Error" "$O/all.log"; echo "details: $O/all.log"
