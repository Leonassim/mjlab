#!/usr/bin/env bash
# mirror_check.sh <recipe>: mirror_check.py with this recipe.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
exec .venv/bin/python scripts/learn/mirror_check.py
