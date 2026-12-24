#!/usr/bin/env bash
# smoke.sh <recipe>: smoke.py with this recipe (scripts/stairs or scripts/recipes).
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
R="$S/$1.env"; [ -f "$R" ] || R="$REPO/scripts/recipes/$1.env"; stairs_env "$R"; export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
exec .venv/bin/python scripts/learn/smoke.py
