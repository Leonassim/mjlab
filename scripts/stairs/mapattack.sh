#!/usr/bin/env bash
# mapattack.sh <recipe> <checkpoint.pt> <label>: mapattack.py with the recipe the policy was trained with, on GROUNDS (floor, stairs, down, block) with SEEDS (0 1). About 2 min each on a GPU
#   (8 GB with PER=40 robots per cell; PER=20 SEEDS="0 1 2 3" beside a training). The mean of the seeds goes to logs/stairs_runs/mapattack/<label>.json: falls, crossings and guard stops in %, per ground, kind and strength. ONLY="right,wall".
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"; cd "$REPO"; export PYTHONPATH=$PWD/src DS_IT=${DS_IT:-47006}; O=logs/stairs_runs/mapattack; mkdir -p $O
stairs_env "$S/$1.env"; export RHPS1_STAIRS_LAND_RAMP_OFF=0; rm -f $O/"$3"_{floor,stairs,down,block}_s*.json
for g in ${GROUNDS:-floor stairs down block}; do for s in ${SEEDS:-0 1}; do GROUND=$g SEED=$s .venv/bin/python scripts/stairs/mapattack.py "$2" "$3" > "$O/$3_${g}_s$s.log" 2>&1 || tail -3 "$O/$3_${g}_s$s.log"; done; done
.venv/bin/python scripts/stairs/mapattack_sum.py "$3"
