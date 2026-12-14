#!/usr/bin/env bash
# real_ref.sh: the robot's REAL lines, 2026-12-14 (windows hold the rests between walks)
cd "$(dirname "${BASH_SOURCE[0]}")"; export CUDA_VISIBLE_DEVICES=; P=../../.venv/bin/python; L=~/logs/rhps1_real/2026-12-14
A=$(ls $L/*17-07-38.bin); B=$(ls $L/*20-57-44.bin)
$P real_metrics.py $A robot_s18 72.1 93.1; $P real_metrics.py $A robot_s28_K1600 100.74 229.5
$P real_metrics.py $B robot_s28_K1200 39.4 59.5; $P real_metrics.py $B robot_s28_K1000 74.1 131.9; $P real_metrics.py $B robot_s28_K800 142.7 216.3
