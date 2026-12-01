#!/usr/bin/env bash
# benchloop.sh: scorecard.sh on every 2000-its checkpoint of the plan's runs (docs/coordination/plan.md), then
# verdict2.py; exits (waking Claude) on a new MILESTONE / REGRESS / PAIR event or a stale local run.
#   rtx4080 runs: checkpoints/rhps1/<run>_<it>/policy.onnx pushed to git (RTX_RUNS)
#   tardis runs:  logs/stairs_runs/<run>.rundir + <run>.env recipe, exported here (LOCAL_RUNS)
cd ~/mjlab-rhps1 || exit 1
RTX_RUNS=${RTX_RUNS:-"tSc2 tScJ2 tSeAC"}; LOCAL_RUNS=${LOCAL_RUNS:-"tScU tScP"}
OUT=logs/stairs_runs/scorecard.txt; DONE=logs/stairs_runs/scorecard_done.txt; touch $OUT $DONE
ev() { local V; V=$(.venv/bin/python scripts/stairs/verdict2.py $OUT docs/coordination/verdicts2.md 2>&1)
  [ -n "$V" ] && { echo "$V"; exit 0; }; }
while true; do
  git pull -q --rebase --autostash 2>/dev/null
  for r in $RTX_RUNS; do for d in checkpoints/rhps1/${r}_*; do c=$(basename $d); it=${c##*_}
    [[ $it =~ ^[0-9]+$ ]] && [ $((it % 2000)) -eq 0 ] && [ -s $d/policy.onnx ] || continue
    grep -qx $c $DONE && continue
    echo $c >> $DONE; bash scripts/stairs/scorecard.sh $PWD/$d/policy.onnx $c $OUT; ev; done; done
  for r in $LOCAL_RUNS; do [ -f logs/stairs_runs/$r.rundir ] || continue; R=logs/rsl_rl/rhps1_tracking/$(cat logs/stairs_runs/$r.rundir)
    for m in $(ls $R 2>/dev/null | grep -oE "model_[0-9]+000\.pt"); do it=${m//[^0-9]/}; c=${r}_$it
      [ $((it % 2000)) -eq 0 ] || continue; grep -qx $c $DONE && continue
      echo $c >> $DONE; sleep 30; o=$PWD/logs/stairs_cand/$c.onnx
      GATE_ENV=$PWD/scripts/stairs/$r.env bash scripts/stairs/export.sh $(basename $R) $m $o >/dev/null 2>&1
      [ -s $o ] && bash scripts/stairs/scorecard.sh $o $c $OUT; ev; done
    n=$(ls -t $R/model_*.pt 2>/dev/null | head -1)
    [ -n "$n" ] && [ $(( $(date +%s) - $(stat -c %Y $n) )) -gt 7200 ] && ! grep -qx "stale $r $(basename $n)" $DONE && {
      echo "stale $r $(basename $n)" >> $DONE; echo "STALE $r: no checkpoint for 2 h ($(basename $n))"; exit 0; }
  done
  sleep 600
done
