#!/usr/bin/env bash
# run.sh <script.py> [args]: run a world-model script with the ob2 recipe environment, CPU only
cd ~/mjlab-rhps1; source scripts/stairs/common.sh; DS_IT=47006 stairs_env scripts/stairs/ob2.env; export RHPS1_STAIRS_LVL_FILE= CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/scripts/wm
s=$1; shift; nice -n 5 .venv/bin/python scripts/wm/$s "$@"
