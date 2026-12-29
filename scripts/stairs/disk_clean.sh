#!/usr/bin/env bash
# disk_clean.sh [-n]: free the disk of this clone (hourly cron on rtx4080; -n = dry run). Only deletes what is elsewhere
# or left over by a run with no file written for DAYS (default 2) days:
#  - checkpoints/rhps1/*/*.{pt,onnx} committed, unmodified and on origin/main: the local copy only. They are marked
#    skip-worktree, so git status stays clean; ckpt_get.sh brings them back. Those named in scripts/ or src/ are kept;
#  - run dirs of logs/rsl_rl/rhps1_tracking: all but the last checkpoint, params and git; every checkpoint
#    is kept if last.pt is there (wandb then holds a single one), until two later runs are finished: then one per 1000;
#  - wandb/run-* (synced online).
set -u
DRY=0; [ "${1:-}" = -n ] && DRY=1
DAYS=${DAYS:-2}; MIN=$((DAYS * 1440))
cd "$HOME/mjlab-rhps1" || exit 1
del() { if [ $DRY = 1 ]; then echo "would delete $*"; else rm -rf -- "$@"; fi; }
stale() { [ -z "$(find "$1" -type f -mmin -$MIN -print -quit)" ]; }

(
  flock -w 600 9 || exit 1
  KEEP=$(grep -rhoE "checkpoints/rhps1/[A-Za-z0-9_]+" scripts src --include=*.sh --include=*.env --include=*.py --include=ckpt_keep.txt | sort -u)
  MOD=$(git ls-files -m -- checkpoints/rhps1)
  find checkpoints/rhps1 -mindepth 2 -type f \( -name '*.pt' -o -name '*.onnx' \) -mmin +$MIN | sort | while read -r f; do
    grep -qxF "$(dirname "$f")" <<< "$KEEP" && continue
    grep -qxF "$f" <<< "$MOD" && continue
    # same blob in the index and on origin/main
    I=$(git rev-parse -q --verify ":$f") && [ "$I" = "$(git rev-parse -q --verify "origin/main:$f")" ] || continue
    if [ $DRY = 1 ]; then echo "would delete $f"; else git update-index --skip-worktree -- "$f" && rm -f -- "$f"; fi
  done
) 9>logs/stairs_runs/git.lock

for R in logs/rsl_rl/rhps1_tracking/20*/; do
  [ -d "$R" ] && stale "$R" || continue
  LAST=$(ls -1v "$R" | grep -E '^model_[0-9]+\.pt$' | tail -1)
  ALL=(); [ -e "$R/last.pt" ] && ALL=(! -name "model_*.pt" ! -name last.pt)
  find "$R" -mindepth 1 -maxdepth 1 ! -name "${LAST:-none}" ! -name params ! -name git "${ALL[@]}" -print0 |
    while IFS= read -r -d '' f; do del "$f"; done
done
# Runs that keep every model (last.pt) and are finished (no file written for 30 min): but for the last two, one model per
# 1000 iterations, the last one and those a later run started from ("from <run> <it>" in the driver logs).
N=0
for R in $(ls -1dr logs/rsl_rl/rhps1_tracking/20*/); do
  [ -e "$R/last.pt" ] && [ -z "$(find "$R" -type f -mmin -30 -print -quit)" ] || continue
  N=$((N + 1)); [ $N -le 2 ] && continue
  LAST=$(ls -1v "$R" | grep -oE '^model_[0-9]+' | tail -1 | grep -oE '[0-9]+')
  FROM=$(grep -hoE "from $(basename "$R") [0-9]+" logs/stairs_runs/night/driver*.log 2>/dev/null | awk '{print $3}' | sort -u)
  for f in "$R"model_*.pt; do
    i=$(basename "$f" .pt); i=${i#model_}; [[ $i =~ ^[0-9]+$ ]] || continue
    [ $((i % 1000)) = 0 ] || [ "$i" = "$LAST" ] || grep -qx "$i" <<< "$FROM" || del "$f"
  done
done
for W in wandb/run-*/; do [ -d "$W" ] && stale "$W" && del "$W"; done
echo "$(date '+%F %H:%M') disk_clean: $(df -h --output=avail,pcent / | tail -1)"
