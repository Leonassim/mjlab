#!/usr/bin/env bash
# tscp_auto.sh [it=10000]: branch tScP (in-place step cost) from rtx4080's tSc2 seed 7 checkpoint, the control of the pair
# (docs/coordination/plan.md). Waits for checkpoints/rhps1/tSc2_<it>/ with model and level file, then for the tardis
# GPU free FREE_MIN min (H1), then resumes at 1792 envs, seed 7, entropy 0, fixed lr 1e-4, as tSc2 runs.
set -u
IT=${1:-10000}; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"
C=checkpoints/rhps1/tSc2_$IT
until [ -s $C/model_$IT.pt ] && [ -s $C/tSc2_lvl.pt ]; do git pull -q --rebase --autostash 2>/dev/null; sleep 300; done
until [ -s $RUNS/tScU.rundir ]; do sleep 120; done  # shares the GPU with tScU, 1792 envs each
free=0
while [ $free -lt ${FREE_MIN:-0} ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
D=tSc2s7_$IT; mkdir -p logs/rsl_rl/rhps1_tracking/$D && cp $C/model_$IT.pt logs/rsl_rl/rhps1_tracking/$D/
cp $C/tSc2_lvl.pt $RUNS/tScP_lvl.pt
MJLAB_RESUME_LR=1e-4 EXTRA_ARGS="--agent.algorithm.schedule fixed --agent.algorithm.learning-rate 1e-4" ENT_COEF=0 \
  NUM_ENVS=1792 SEED=7 STAIRS_ENV=$S/tScP.env bash $S/train_s50.sh tScP $D model_$IT.pt
sleep 120; grep -m1 -oE "20[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9-]+" $RUNS/tScP.log > $RUNS/tScP.rundir
echo "tScP running in $(cat $RUNS/tScP.rundir)"
