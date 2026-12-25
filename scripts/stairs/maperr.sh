#!/usr/bin/env bash
# maperr.sh <vision onnx> <label> [blind onnx]: what a wrong but plausible map does. A real 40 x 40 cm block, 6.5 cm, and the camera is shown another one:
#   lower, higher, further, nearer, absent (hidden), or a block that does not exist (ghost). 4 distances x 2 side offsets each, slot 2 and the map of the simulated camera.
#   The blind walker (slot 1) meets the same block, and lower ones, without any map. P cells at a time (3). SC="ok low2": some scenes only.
#   m_*: the same errors on a map with a margin on the safe side, blocks shown 1 cm higher and 2.5 cm shorter at each end (off unless named in SC).
#   One line per scene: crossed / still standing without crossing / fell.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1; O=$(realpath "$1"); L=$2; B=${3:+$(realpath "$3")}; D=logs/stairs_runs/maperr/$L; mkdir -p "$D"; export O B D J=1 STARTS="0.30 0"
one() { s=$1 h=$2 seen=$3 dx=$4 cut=$5 x=$6 y=$7; f=$D/${s}_x${x}_y$y.txt; [ -s "$f" ] && grep -q "fall" "$f" && return
  read -r x1 a b y0 y1 < <(python3 -c "print(round($x+.4,3), round($x+$dx+$cut,3), round($x+.4+$dx-$cut,3), round($y-.2,2), round($y+.2,2))")
  if [ "${s#blind}" != "$s" ]; then RLQP_BOXES="$x $x1 $y0 $y1 $h" bash scripts/stairs/stairctl.sh "$s" "$B" 1 "$h" > "$f" 2>&1
  else RLQP_VISION=1 RLQP_BOXES="$x $x1 $y0 $y1 $h" RLQP_VISION_BOXES="$a $b $y0 $y1 $seen" bash scripts/stairs/stairctl.sh "$s" "$O" 2 "$h" > "$f" 2>&1; fi; }
export -f one
T="ok 0.065 0.065 0 0
low1 0.065 0.055 0 0
low2 0.065 0.045 0 0
high2 0.065 0.085 0 0
far5 0.065 0.065 0.05 0
near5 0.065 0.065 -0.05 0
hidden 0.065 0.0 0 0
ghost 0.001 0.065 0 0"
M="m_ok 0.065 0.075 0 0.025
m_low2 0.065 0.055 0 0.025
m_high2 0.065 0.095 0 0.025
m_far5 0.065 0.075 0.05 0.025
m_near5 0.065 0.075 -0.05 0.025"
[ -n "$B" ] && T+=$'\nblind1 0.001 0 0 0\nblind3 0.003 0 0 0\nblind6 0.006 0 0 0\nblind10 0.01 0 0 0\nblind20 0.02 0 0 0\nblind40 0.04 0 0 0\nblind65 0.065 0 0 0'
[ -n "$SC" ] && T=$(grep -E "^($(tr ' ' '|' <<< "$SC")) " <<< "$T"$'\n'"$M")
while read -r s; do for x in ${XS:-0.6 0.7 0.8 0.9}; do for y in ${YS:--0.05 0.05}; do echo "$s $x $y"; done; done; done <<< "$T" | xargs -P "${P:-3}" -L1 bash -c 'one "$@"' _
awk '{print $1}' <<< "$T" | while read -r s; do n=$(cat "$D/${s}"_x*.txt | grep -c "fall"); c=$(cat "$D/${s}"_x*.txt | grep -c "fall none.*platform 1 down 1"); f=$(cat "$D/${s}"_x*.txt | grep "fall" | grep -vc "fall none")
  echo "MAPERR $L $s: runs $n crossed $c standing $((n - c - f)) fell $f"; done
