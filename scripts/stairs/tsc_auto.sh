#!/usr/bin/env bash
# tsc_auto.sh: wait until the tardis GPU has no compute process for 45 min (Léo's H1 done), then train tSc from
# scratch (train_s50 defaults: entropy 0.002, ramps), and at model_3000 resume it with entropy 0 and a fixed lr 1e-4
# (the tS -> tSe step, done by hand before). Writes the current run dir to $RUNS/tSc.rundir for the bench loop.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"
free=0
while [ $free -lt ${FREE_MIN:-45} ]; do  # 45 min default: H1 is followed by an H1 standing run
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
newest() { ls -td logs/rsl_rl/rhps1_tracking/20*/ | head -1 | xargs basename; }
STAIRS_ENV=$S/tSc.env bash $S/train_s50.sh tSc; sleep 120; D=$(newest); echo $D > $RUNS/tSc.rundir
until [ -f logs/rsl_rl/rhps1_tracking/$D/model_3000.pt ]; do sleep 120; done; sleep 60
P=$(for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ "$(readlink /proc/$q/cwd)" = "$PWD" ] && echo $q; done | head -1)  # ours only, never H1
[ -n "$P" ] && kill -TERM $P
while kill -0 $P 2>/dev/null; do sleep 5; done
cp $RUNS/tSc_lvl.pt $RUNS/tSc2_lvl.pt 2>/dev/null
MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" ENT_COEF=0 \
  STAIRS_ENV=$S/tSc.env bash $S/train_s50.sh tSc2 $D model_3000.pt
sleep 120; newest > $RUNS/tSc.rundir
echo "tSc2 running in $(cat $RUNS/tSc.rundir)"
