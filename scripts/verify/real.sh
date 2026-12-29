#!/usr/bin/env bash
# real.sh <label> [number of logs, default 1 | path of a log here]: copy the last log(s) of the robot to ~/logs/rhps1_real/<date>, add them to ~/logs/REAL_LOGS.txt, print pushes, drive lag, landings, gait, symmetry, shaking and load of the knees.
# Reads the robot PC, never writes or deletes there. Refuses while the controller still writes the log.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; L=${1:?label}; N=${2:-1}; H=rhps1user@rhps1c.s.aist.go.jp; D=rl_deploy/logs; SSH="ssh -o BatchMode=yes -o ConnectTimeout=8 $H"
if [ -f "$N" ]; then F=("$N"); else
  $SSH 'ps -eo comm= | grep -qxE "rtcd2?"' && { echo "the controller still runs: stop it first"; exit 1; }
  mapfile -t R < <($SSH "ls -t $D/mc-control-NewRLQPController-2*.bin | head -$N"); [ ${#R[@]} -gt 0 ] || { echo "no log"; exit 1; }; F=()
  for r in "${R[@]}"; do b=$(basename "$r"); d=$HOME/logs/rhps1_real/$(sed -E 's/.*Controller-([0-9]{4}-[0-9]{2}-[0-9]{2}).*/\1/' <<< "$b"); mkdir -p "$d"; F+=("$d/$b")
    [ -f "$d/$b" ] && [ "$(stat -c %s "$d/$b")" = "$($SSH stat -c %s "$r")" ] || scp -q -o BatchMode=yes "$H:$r" "$d/$b"
    a=$(sha256sum "$d/$b" | cut -d' ' -f1); [ "$a" = "$($SSH sha256sum "$r" | cut -d' ' -f1)" ] || { echo "copy of $b differs"; exit 1; }
    grep -q "$a" ~/logs/REAL_LOGS.txt || echo "$(stat -c %s "$d/$b") $a ${d#"$HOME"/}/$b" >> ~/logs/REAL_LOGS.txt; echo "LOG $L $(date +%T) $d/$b $(($(stat -c %s "$d/$b") / 1000000)) MB"; done; fi
source ~/ff_drive/robot_env.sh > /dev/null 2>&1; T=$(mktemp -d); PY=.venv/bin/python; C=NewRLQPController_
for f in "${F[@]}"; do i=$(basename "$f" .bin); i=${i: -8}  # a robot log is 1 to 6 GB: keep the channels that are read
  mc_bin_utils extract "$f" "$T/s" --keys qIn qOut Accelerometer_angularVelocity FloatingBase_position FloatingBase_orientation ${C}RL_q ${C}RL_currentAction ${C}RL_currentObservation ${C}velCmd ${C}joint_torque_Nm ${C}joint_current_A current_L_KNEE_P current_R_KNEE_P LeftFootForceSensor RightFootForceSensor > /dev/null 2>&1
  s=$T/s.bin; [ -f "$s" ] || { echo "extraction of $f failed"; continue; }
  (LABEL=$L /usr/bin/python3 scripts/verify/pushes.py "$s" > "$T/$i.1" 2>/dev/null) & ($PY scripts/verify/lag.py "$s" "$L" > "$T/$i.2" 2>/dev/null) & ($PY scripts/stairs/real_metrics.py "$s" "$L" > "$T/$i.3" 2>/dev/null) & wait
  ($PY scripts/verify/gait.py "$s" "$L" > "$T/$i.4" 2>/dev/null) & ($PY scripts/verify/symmetry.py "$s" "$L" > "$T/$i.5" 2>/dev/null) & (/usr/bin/python3 scripts/verify/shaking.py "$s" "$L" > "$T/$i.6" 2>/dev/null) & (/usr/bin/python3 scripts/verify/knees.py "$s" "$L" > "$T/$i.7" 2>/dev/null) & wait; [ -n "${KEEP:-}" ] && mv "$s" "$KEEP"; rm -f "$s"; done
cat "$T"/*.[1-7] | cut -c1-420; rm -rf "$T"
