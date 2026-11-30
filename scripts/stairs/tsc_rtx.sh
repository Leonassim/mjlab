#!/usr/bin/env bash
# tsc_rtx.sh <seed>: rtx4080 variant of tsc_auto.sh (GPU shared with another run, so 1792 envs and the handoff kills
# the tSc process by its own PID, not by cwd). tSc from scratch, then at model_3000 resume as tSc2 with entropy 0 and
# a fixed lr 1e-4; starts level_watch and oseq_watch on tSc2 and logs the run dirs to docs/coordination/rtx4080.md.
set -u
SEED=$1; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"
NUM_ENVS=1792 SEED=$SEED STAIRS_ENV=$S/tSc.env bash $S/train_s50.sh tSc
sleep 120; D=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/tSc.log); echo $D > $RUNS/tSc.rundir
P=$(for q in $(pgrep -x python 2>/dev/null; ps -eo pid=,args= | awk '/bin\/train/ && /python/ {print $1}'); do tr '\0' '\n' < /proc/$q/environ 2>/dev/null | grep -qx "RHPS1_STAIRS_LVL_FILE=$RUNS/tSc_lvl.pt" && echo $q; done | sort -u | head -1)
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') tSc (tSc.env, seed $SEED, 1792 envs, from scratch, HEAD $(git rev-parse --short HEAD)): run $D; tSeO3 stopped at ~34000." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: tSc launched on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
until [ -f logs/rsl_rl/rhps1_tracking/$D/model_3000.pt ]; do grep -q Traceback $RUNS/tSc.log && exit 1; sleep 120; done; sleep 60
[ -n "$P" ] && kill -TERM $P; while kill -0 $P 2>/dev/null; do sleep 5; done; sleep 10
cp $RUNS/tSc_lvl.pt $RUNS/tSc2_lvl.pt 2>/dev/null
MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" ENT_COEF=0 \
  NUM_ENVS=1792 SEED=$SEED STAIRS_ENV=$S/tSc.env bash $S/train_s50.sh tSc2 $D model_3000.pt
sleep 120; D2=$(grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/tSc2.log); echo $D2 > $RUNS/tSc.rundir
( flock 9; git pull -q --rebase origin main
  echo "- $(date '+%F %H:%M') tSc2 (tSc resumed at 3000, entropy 0, fixed lr 1e-4, seed $SEED): run $D2." >> docs/coordination/rtx4080.md
  git add docs/coordination/rtx4080.md && git commit -qm "Coordination: tSc2 handoff on rtx4080" && git push -q origin main ) 9>$RUNS/git.lock
nohup $S/level_watch.sh tSc2 $D2 tSc.env 3500 60000 > $RUNS/level_watch_tSc2.out 2>&1 &
nohup $S/oseq_watch.sh tSc2 $D2 tSc.env 4000 60000 > $RUNS/oseq_watch_tSc2.out 2>&1 &
echo "tSc2 running in $D2"
