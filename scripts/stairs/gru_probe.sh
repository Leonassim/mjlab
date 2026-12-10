#!/usr/bin/env bash
# gru_probe.sh <student.pt> <out_dir> [label] [-- VAR=VAL...]: GRU terrain-height probe (gru_probe.py) on the GPU at
# low priority, in the env of the student's run (env.txt next to it, or STUDENT_ENV=<env.txt>).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
P=$1; O=$2; L=${3:-}; shift 2; [ $# -gt 0 ] && [ "$1" != "--" ] && shift
[ "${1:-}" = "--" ] && shift
cd "$REPO"
E=${STUDENT_ENV:-$(dirname "$P")/env.txt}
set -a; source <(grep -E '^[A-Z_0-9]+=' "$E"); set +a
N=${PROBE_ENVS:-256}; LV=$RUNS/probe_lvl_$N.pt   # the s50e teacher levels, frozen, as the students were trained
[ -f "$LV" ] || .venv/bin/python -c "import torch,sys; d=torch.load(sys.argv[1]); n=int(sys.argv[3]); torch.save({k: v[:n].clone() for k, v in d.items()}, sys.argv[2])" checkpoints/rhps1/s50e_50hz_15000/s50e_lvl.pt "$LV" "$N"
export RHPS1_DEPTH=1 RHPS1_HEAD_HOLD=1 RHPS1_STAIRS_LVL_FILE=$LV RHPS1_STAIRS_LVL_FREEZE=1 "$@"
nice -n 15 .venv/bin/python "$S/gru_probe.py" "$P" "$O" $L 2>&1 | grep -v 'linesearch\|warn_overflow'
