#!/usr/bin/env bash
# walkloop.sh: walkbench.sh on every new checkpoints/rhps1/<run>_<it>/policy.onnx (git), WALK lines in
# logs/stairs_runs/walk.txt. Exits (waking Claude) on a fall after a clean checkpoint, or when a checkpoint beats the run's best.
#   WALK_RUNS="wk200:0.005 wk50:0.02": run name and policy step (s); STEP: only iterations that are multiples of it.
cd ~/mjlab-rhps1 || exit 1
OUT=logs/stairs_runs/walk.txt; DONE=logs/stairs_runs/walk_done.txt; touch $OUT $DONE
STEP=${STEP:-500}
while true; do
  git pull -q --rebase --autostash 2>/dev/null
  for rs in ${WALK_RUNS:-wk200:0.005}; do r=${rs%%:*}; ps=${rs##*:}
    for d in checkpoints/rhps1/${r}_*; do c=$(basename $d); it=${c##*_}
      [[ $it =~ ^[0-9]+$ ]] && [ $((it % STEP)) -eq 0 ] && [ -s $d/policy.onnx ] || continue
      grep -qx $c $DONE && continue
      echo $c >> $DONE
      L=$(RLQP_BENCH_POLICY_STEP=$ps bash scripts/stairs/walkbench.sh $PWD/$d/policy.onnx $c $OUT)
      # A fall wakes only once the run has walked a whole bench (>= 20 swings): from-scratch runs stand, then fall.
      echo "$L" | grep -q "fall none" || { grep -qE "^WALK ${r}_[0-9]*: fall none.* n([2-9][0-9]|[0-9]{3})( |$)" $OUT && { echo "FALL $L"; exit 0; }; continue; }
      V=$(.venv/bin/python scripts/stairs/walk_verdict.py $OUT $r 2>&1) && [ -n "$V" ] && { echo "$V"; exit 0; }
    done
  done
  sleep 120
done
