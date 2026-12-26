#!/usr/bin/env bash
# drives.sh "<name> [VAR=value]..."... -- [policy.onnx label HISTORY]...: one policy in mc_mujoco under several drive settings, 6 walks each (2 delays, 0 or 2 pushes).
#   Plant of verify.sh with the drives at 0.70 of nominal (measured) and hips at 7000. Same lock as verify.sh.
#   Settings (~/ff_drive/src/rhps1_drive.h): MC_MUJOCO_RHPS1_{VFF,SOFT,SOFT_ANKLE,KP3_CROTCH,KI_CROTCH}, VFF 1 = full velocity offset, SOFT = share of KP3 kept at hips and knees.
V=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); W=$(cd "$V/../.." && pwd); S=$W/scripts/stairs; PY=$W/.venv/bin/python; cd "$W" || exit 1
C=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do C+=("$1"); shift; done; shift
[ $# -ge 3 ] || { sed -n 2,4p "${BASH_SOURCE[0]}"; exit 1; }
O=$W/logs/verify/drives_$(date +%m%d-%H%M%S); mkdir -p "$O"; exec 8> "$W/logs/verify/lock"; flock 8
[[ "${LD_LIBRARY_PATH:-}" == *"$HOME/install/lib"* ]] || source ~/ff_drive/robot_env.sh  # without it mc_mujoco finds no library
export PATH=${SHIM:-$HOME/ff_drive/shim}:$PATH MC_MUJOCO_RHPS1_K_KNEE=8600 MC_MUJOCO_RHPS1_C_KNEE=8 RHPS1_LEG_ARMATURE=0.03 MC_MUJOCO_RHPS1_DRIVE_ROT=KNEE MC_MUJOCO_RHPS1_C_HIP=30 MC_MUJOCO_RHPS1_K_HIP=7000
export MC_MUJOCO_RHPS1_DRIVE_SCALE=${SCALE:-0.70} RLQP_BENCH_POSTURE_K=1000 RLQP_BENCH_POLICY_STEP=0.02 BASE_SLOT=1
walk() { export RLQP_BENCH_DELAY_MS=$3; [ "$4" != 0 ] && export MC_MUJOCO_RHPS1_PUSH="0.15 $5"; [ "$6" = 1 ] && export RLQP_BENCH_DEEP_HISTORY=1; [ $# -gt 6 ] && export "${@:7}"
  n=$2_d$3_push$4; KEEP_LOGS=$O bash "$V/sbx.sh" bash "$S/walkbench.sh" "$1" "$n" < /dev/null > "$O/$n.txt" 2>&1; b=$O/$n.bin; [ -f "$b" ] || return
  { [ "$4" = 0 ] && CUDA_VISIBLE_DEVICES= $PY "$S/real_metrics.py" "$b" "$n"; $PY "$V/hipload.py" "$b" "$n"; [ "$4" = 0 ] && $PY "$V/lag.py" "$b" "$n"; } >> "$O/$n.txt" 2>&1; rm -f "$b"; }
while [ $# -ge 3 ]; do P=$1 L=$2 H=$3; shift 3; [[ $P =~ ^[0-9]+$ ]] || { P=$(realpath "$P"); [ -f "$P" ] || { echo "no policy: $P"; continue; }; }
  for c in "${C[@]}"; do read -r name set <<< "$c"; for d in 10 20; do for p in "0 0 0" "1 8.0 2.5" "2 10.1 2.6"; do read -r i a b <<< "$p"
    ( walk "$P" "${L}_$name" $d $i "$a $b" $H $set ) & while [ "$(jobs -rp | wc -l)" -ge 6 ]; do wait -n; done; done; done; done
done; wait
cat "$O"/*.txt | grep -E "^(WALK|REAL|HIPLOAD|LAG)" | cut -c1-420 > "$O/all.log"; echo "details: $O/all.log"
echo "falls:"; for f in "$O"/*_push*.txt; do n=$(basename "$f" .txt); echo "$(sed -E 's/_d[0-9]+_push[0-9]$//' <<< "$n") $(grep -oE 'fall [^|]*' "$f" | head -1)"; done | awk '{k=$1; t[k]++; if($3!="none") f[k]++} END{for(k in t) print "  "k, f[k]+0"/"t[k]}' | sort
grep -E "push0" "$O/all.log" | cut -c1-360; echo DRIVESDONE
