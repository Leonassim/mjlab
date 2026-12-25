#!/usr/bin/env bash
# mapattack.sh <recipe> <checkpoint.pt> <label>: mapattack.py with the recipe the policy was trained with. On the floor, then on a step. About 2 x 2 min on a GPU. PER robots per cell (80), DEV, SEED, ONLY="right,wall".
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"; export PYTHONPATH=$PWD/src DS_IT=${DS_IT:-47006}
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0
for g in ${GROUNDS:-floor step}; do GROUND=$g .venv/bin/python scripts/stairs/mapattack.py "$2" "$3"; done
