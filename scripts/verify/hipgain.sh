#!/usr/bin/env bash
# hipgain.sh [policy.onnx label HISTORY]...: does KI[2] = 0.02 Hz at the hip roll and pitch drives (45 today, KP3 30 kept) help the whole robot in mc_mujoco?
#   Same walks as verify.sh, drives at 0.70 of nominal (measured), hidden hip spring 7000. The hip yaw has no drive model here: unchanged. Same lock as verify.sh.
V=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); W=$(cd "$V/../.." && pwd); S=$W/scripts/stairs; PY=$W/.venv/bin/python; cd "$W"
O=$W/logs/verify/hipgain_$(date +%m%d-%H%M%S); mkdir -p "$O"; exec 8> "$W/logs/verify/lock"; flock 8
export PATH=$HOME/ff_drive/shim:$PATH MC_MUJOCO_RHPS1_K_KNEE=8600 MC_MUJOCO_RHPS1_C_KNEE=8 RHPS1_LEG_ARMATURE=0.03 MC_MUJOCO_RHPS1_DRIVE_ROT=KNEE MC_MUJOCO_RHPS1_C_HIP=30 MC_MUJOCO_RHPS1_K_HIP=7000
export MC_MUJOCO_RHPS1_DRIVE_SCALE=${SCALE:-0.70} RLQP_BENCH_POSTURE_K=1000 RLQP_BENCH_POLICY_STEP=0.02 BASE_SLOT=27
walk() { export MC_MUJOCO_RHPS1_KI_CROTCH=$3 RLQP_BENCH_DELAY_MS=$4; [ "$5" != 0 ] && export MC_MUJOCO_RHPS1_PUSH="0.15 $6"; [ "$7" = 1 ] && export RLQP_BENCH_DEEP_HISTORY=1
  n=$2_ki$3_d$4_push$5; KEEP_LOGS=$O bash ~/ff_drive/sbx.sh bash "$S/walkbench.sh" "$1" "$n" < /dev/null > "$O/$n.txt" 2>&1; b=$O/$n.bin; [ -f "$b" ] || return
  { [ "$5" = 0 ] && CUDA_VISIBLE_DEVICES= $PY "$S/real_metrics.py" "$b" "$n"; $PY "$V/hipload.py" "$b" "$n"; [ "$5" = 0 ] && $PY "$V/lag.py" "$b" "$n"; } >> "$O/$n.txt" 2>&1; rm -f "$b"; }
while [ $# -ge 3 ]; do P=$1 L=$2 H=$3; shift 3; [[ $P =~ ^[0-9]+$ ]] || { P=$(realpath "$P"); [ -f "$P" ] || { echo "no policy: $P"; continue; }; }  # the bench runs from another folder
  for d in 10 20; do for ki in 45 0.02; do for p in "0 0 0" "1 8.0 2.5" "2 10.1 2.6"; do read -r i a b <<< "$p"
    ( walk "$P" "$L" $ki $d $i "$a $b" $H ) & while [ "$(jobs -rp | wc -l)" -ge 6 ]; do wait -n; done; done; done; done
done; wait
cat "$O"/*.txt | grep -E "^(WALK|REAL|HIPLOAD|LAG)" | cut -c1-420 > "$O/all.log"; echo "details: $O/all.log"
echo "falls:"; for f in "$O"/*_push*.txt; do n=$(basename "$f" .txt); echo "$(sed -E 's/_d[0-9]+_push[0-9]$//' <<< "$n") $(grep -oE 'fall [^|]*' "$f" | head -1)"; done | awk '{k=$1; t[k]++; if($3!="none") f[k]++} END{for(k in t) print "  "k, f[k]+0"/"t[k]}' | sort
grep -E "push0" "$O/all.log" | cut -c1-360
