#!/usr/bin/env bash
# merge_distill.sh <tag> <walker.pt> <climber.pt> [merge_distill.py args]: one policy from two (merge_distill.py), recipe STAIRS_ENV (default vm1.env).
# LVL=<level file>: starting levels, cut to ENVS robots; without it INIT_LEVEL of the recipe. FG=1: stay in the foreground.
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TAG=$1; W=$2; C=$3; shift 3
cd "$REPO"; export DS_IT=${DS_IT:-47006}
stairs_env "${STAIRS_ENV:-$S/vm1.env}"
ENVS=${ENVS:-4096}
export RHPS1_STAIRS_LVL_FREEZE=1  # a student that falls while it learns must not bring the obstacles down
if [ -n "${LVL:-}" ]; then export RHPS1_STAIRS_LVL_FILE=$RUNS/${TAG}_lvl.pt
  .venv/bin/python -c "import torch,sys; d=torch.load(sys.argv[1]); n=int(sys.argv[3]); torch.save({k: v[:n].clone() for k, v in d.items()}, sys.argv[2])" "$LVL" "$RHPS1_STAIRS_LVL_FILE" "$ENVS"; fi
[ -n "${FG:-}" ] && exec .venv/bin/python "$S/merge_distill.py" --walk "$W" --climb "$C" --tag "$TAG" --envs "$ENVS" "$@"
nohup .venv/bin/python "$S/merge_distill.py" --walk "$W" --climb "$C" --tag "$TAG" --envs "$ENVS" "$@" > "$RUNS/$TAG.log" 2>&1 &
echo "$TAG PID $! log $RUNS/$TAG.log"
