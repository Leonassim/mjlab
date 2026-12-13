#!/usr/bin/env bash
# decide.sh <run> <last it> [policy step 0.005] [min lift cm 3.7]: one unattended decision. walkbench.sh on every checkpoint of
# the run up to <last it>, then pushgrid.sh and start_slip.py on the two best ones (no fall, fewest failures, highest lift).
# Ends early after 3 falls in a row without pushes, or 90 min without a new checkpoint. Prints one compact summary.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
RUN=$1; LAST=$2; export RLQP_BENCH_POLICY_STEP=${3:-0.005}; LIFT=${4:-3.7}; R=logs/stairs_runs; K=$(mktemp -d); bad=0; idle=0
its() { ls -d checkpoints/rhps1/${RUN}_* 2>/dev/null | sed 's/.*_//' | grep -x '[0-9]*' | sort -n; }
while true; do
  git pull -q --rebase --autostash >/dev/null 2>&1; new=0
  for it in $(its); do
    c=${RUN}_$it; [ "$it" -le "$LAST" ] && ! grep -q "^WALK $c:" $R/walk.txt && [ -s checkpoints/rhps1/$c/policy.onnx ] || continue
    new=1; L=$(bash scripts/stairs/walkbench.sh "$PWD/checkpoints/rhps1/$c/policy.onnx" $c $R/walk.txt < /dev/null)
    case "$L" in *"fall none"*) bad=0;; *) bad=$((bad + 1));; esac
    [ $bad -ge 3 ] && { echo "STOP $RUN: 3 falls in a row without pushes, last $c"; break 2; }
  done
  [ "$(its | tail -1)" -ge "$LAST" ] 2>/dev/null && [ $new = 0 ] && break
  [ $new = 1 ] && idle=0 || idle=$((idle + 1))
  [ $idle -ge 45 ] && { echo "IDLE $RUN: no new checkpoint for 90 min"; break; }
  sleep 120
done
.venv/bin/python scripts/stairs/walk_table.py $RUN
for c in $(.venv/bin/python scripts/stairs/walk_table.py $RUN --best 2 --lift $LIFT); do
  P=$PWD/checkpoints/rhps1/$c/policy.onnx
  grep -q "^WALK $c@0.3~" $R/pushgrid.txt || bash scripts/stairs/pushgrid.sh $P $c > /dev/null
  KEEP_LOGS=$K bash scripts/stairs/walkbench.sh $P $c > /dev/null
  .venv/bin/python scripts/stairs/start_slip.py $K/$c.bin $c; rm -f $K/$c.bin
done
.venv/bin/python scripts/stairs/pushgrid.py
