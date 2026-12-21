#!/usr/bin/env bash
# map_distill.sh <tag> <teacher.pt> <level file> [map_distill.py args]: DAgger of the camera-map student (recipe STAIRS_ENV,
# default tVDS2.env: camera defects + frozen levels). The level file is cut to ENVS (levels only load on a size match).
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TAG=$1; T=$2; L=$3; shift 3
cd "$REPO"; export DS_IT=${DS_IT:-47006}
stairs_env "${STAIRS_ENV:-$S/tVDS2.env}"
ENVS=${ENVS:-4096}; export RHPS1_STAIRS_LVL_FILE=$RUNS/${TAG}_lvl.pt
.venv/bin/python -c "import torch,sys; d=torch.load(sys.argv[1]); n=int(sys.argv[3]); torch.save({k: v[:n].clone() for k, v in d.items()}, sys.argv[2])" "$L" "$RHPS1_STAIRS_LVL_FILE" "$ENVS"
[ -n "${FG:-}" ] && exec .venv/bin/python "$S/map_distill.py" --teacher "$T" --tag "$TAG" --envs "$ENVS" "$@"
nohup .venv/bin/python "$S/map_distill.py" --teacher "$T" --tag "$TAG" --envs "$ENVS" "$@" > "$RUNS/$TAG.log" 2>&1 &
echo "$TAG PID $! log $RUNS/$TAG.log"
