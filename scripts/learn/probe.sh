#!/usr/bin/env bash
# probe.sh <recipe> <checkpoint tag>: probe.py with this recipe, on the CPU. Output on the terminal.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=${LAND_OFF:-0} RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
exec .venv/bin/python scripts/learn/probe.py "$(ls ${CKROOT:-checkpoints/rhps1}/$2/model_*.pt | head -1)"
