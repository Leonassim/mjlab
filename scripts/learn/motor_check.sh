#!/usr/bin/env bash
# motor_check.sh <recipe>: motor_check.py with this recipe.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
exec .venv/bin/python scripts/learn/motor_check.py
