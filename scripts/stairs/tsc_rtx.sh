#!/usr/bin/env bash
# tsc_rtx.sh <seed> [tag=tSc] [recipe=tSc.env]: rtx4080 variant of tsc_auto.sh (GPU shared with another run, so 1792 envs and the handoff kills
# the tSc process by its own PID, not by cwd). tSc from scratch, then at model_3000 resume as tSc2 with entropy 0 and
# a fixed lr 1e-4; starts level_watch and oseq_watch on tSc2 and logs the run dirs to docs/coordination/rtx4080.md.
set -u
SEED=$1; T=${2:-tSc}; E=${3:-tSc.env}; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"
NUM_ENVS=1792 SEED=$SEED STAIRS_ENV=$S/$E bash $S/train_s50.sh $T
sleep 120; D=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/$T.log); echo $D > $RUNS/$T.rundir
P=$(for q in $(pgrep -x python 2>/dev/null; ps -eo pid=,args= | awk '/bin\/train/ && /python/ {print $1}'); do tr '\0' '\n' < /proc/$q/environ 2>/dev/null | grep -qx "RHPS1_STAIRS_LVL_FILE=$RUNS/${T}_lvl.pt" && echo $q; done | sort -u | head -1)
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') $T ($E, seed $SEED, 1792 envs, from scratch, HEAD $(git rev-parse --short HEAD)): run $D." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: $T launched on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
until [ -f logs/rsl_rl/rhps1_tracking/$D/model_3000.pt ]; do grep -q Traceback $RUNS/$T.log && exit 1; sleep 120; done; sleep 60
[ -n "$P" ] && kill -TERM $P; while kill -0 $P 2>/dev/null; do sleep 5; done; sleep 10
cp $RUNS/${T}_lvl.pt $RUNS/${T}2_lvl.pt 2>/dev/null
MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" ENT_COEF=0 \
  NUM_ENVS=1792 SEED=$SEED STAIRS_ENV=$S/$E bash $S/train_s50.sh ${T}2 $D model_3000.pt
sleep 120; D2=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/${T}2.log); echo $D2 > $RUNS/$T.rundir
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') ${T}2 ($T resumed at 3000, entropy 0, fixed lr 1e-4, seed $SEED): run $D2." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: ${T}2 handoff on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
nohup $S/level_watch.sh ${T}2 $D2 $E 3500 60000 > $RUNS/level_watch_${T}2.out 2>&1 &
nohup $S/oseq_watch.sh ${T}2 $D2 $E 4000 60000 > $RUNS/oseq_watch_${T}2.out 2>&1 &
echo "${T}2 running in $D2"
