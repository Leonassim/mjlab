#!/usr/bin/env bash
# speed.sh <recipe> [checkpoint tag]: speed.py with this recipe (SP_* variables passed through).
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=${LAND_OFF:-0} RHPS1_STAIRS_LVL_FILE=$RUNS/probe_none.pt
C=${2:+$(ls checkpoints/rhps1/$2/model_*.pt | head -1)}
exec .venv/bin/python scripts/learn/speed.py $C
