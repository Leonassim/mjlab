#!/usr/bin/env bash
# oseq_watch.sh <tag> <run> <recipe.env> <first> <stop_it>: every 1000 its, run oseq_eval (CPU) on model_<it> with the
# recipe env and append its per-pattern fall/ratio lines to docs/coordination/rtx4080.md, then commit and push
# (git serialized with level_watch through logs/stairs_runs/git.lock).
set -u
TAG=$1; RUN=$2; ENVF=$3; IT=$4; STOP=$5
REPO=$HOME/mjlab-rhps1; cd "$REPO"
R=logs/rsl_rl/rhps1_tracking/$RUN; LOG=logs/stairs_runs/$TAG.log; OUT=logs/stairs_runs/oseq_$TAG.txt
while [ "$IT" -le "$STOP" ]; do
  until [ -s "$R/model_$IT.pt" ]; do grep -q Traceback "$LOG" && exit 1; sleep 60; done
  sleep 20
  (source scripts/stairs/common.sh; stairs_env "scripts/stairs/$ENVF" >/dev/null 2>&1; export RHPS1_STAIRS_LVL_FILE=
   BENCH_DEV=cpu CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/stairs/oseq_eval.py "$RUN" "model_$IT.pt" "${TAG}_$IT" 2>&1 \
     | grep -E "^OSEQ|chute" | sed -E 's/ \| fuite.*//' > "$OUT.tmp")
  cat "$OUT.tmp" >> "$OUT"
  ( flock 9
    git pull -q --rebase origin main
    { echo; echo "- oseq_eval ${TAG}_$IT (run $RUN, CPU):"; sed 's/^/    /' "$OUT.tmp"; } >> docs/coordination/rtx4080.md
    git add docs/coordination/rtx4080.md && git commit -qm "Coordination: oseq_eval ${TAG} $IT" && git push -q origin main
  ) 9>logs/stairs_runs/git.lock
  IT=$((IT + 1000))
done
