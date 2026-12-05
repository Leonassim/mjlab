#!/usr/bin/env bash
# [NUM_ENVS=1792] tsc_rtx.sh <seed> [tag=tSc] [recipe=tSc.env] [resumed tag=<tag>2]: rtx4080 variant of tsc_auto.sh (GPU shared with another run, so 1792 envs and the handoff kills
# the tSc process by its own PID, not by cwd). tSc from scratch, then at model_3000 resume as tSc2 with entropy 0 and
# a fixed lr 1e-4, deletes the pre-handoff run; starts level_watch on tSc2 and logs the run dirs to docs/coordination/rtx4080.md.
set -u
N=${NUM_ENVS:-1792}; SEED=$1; T=${2:-tSc}; E=${3:-tSc.env}; T2=${4:-${T}2}; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"
NUM_ENVS=$N SEED=$SEED STAIRS_ENV=$S/$E bash $S/train_s50.sh $T
sleep 120; D=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/$T.log); echo $D > $RUNS/$T.rundir
P=$(for q in $(pgrep -x python 2>/dev/null; ps -eo pid=,args= | awk '/bin\/train/ && /python/ {print $1}'); do tr '\0' '\n' < /proc/$q/environ 2>/dev/null | grep -qx "RHPS1_STAIRS_LVL_FILE=$RUNS/${T}_lvl.pt" && echo $q; done | sort -u | head -1)
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') $T ($E, seed $SEED, $N envs, from scratch, HEAD $(git rev-parse --short HEAD)): run $D." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: $T launched on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
until [ -f logs/rsl_rl/rhps1_tracking/$D/model_3000.pt ]; do grep -q Traceback $RUNS/$T.log && exit 1; sleep 120; done; sleep 60
[ -n "$P" ] && kill -TERM $P; while kill -0 $P 2>/dev/null; do sleep 5; done; sleep 10
cp $RUNS/${T}_lvl.pt $RUNS/${T2}_lvl.pt 2>/dev/null
MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" ENT_COEF=0 \
  NUM_ENVS=$N SEED=$SEED STAIRS_ENV=$S/$E bash $S/train_s50.sh $T2 $D model_3000.pt
sleep 120; D2=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/$T2.log); echo $D2 > $RUNS/$T.rundir
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') $T2 ($T resumed at 3000, entropy 0, fixed lr 1e-4, seed $SEED): run $D2." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: $T2 handoff on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
bash $S/run_cleanup.sh $RUNS/$T.log $D   # pre-handoff run: model_3000 already loaded
nohup $S/level_watch.sh $T2 $D2 $E 3500 60000 > $RUNS/level_watch_$T2.out 2>&1 &
echo "$T2 running in $D2"
