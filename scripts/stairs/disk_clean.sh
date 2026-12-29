#!/usr/bin/env bash
# disk_clean.sh [-n]: free the disk of this clone (hourly cron on rtx4080; -n = dry run). Only deletes what is elsewhere
# or left over by a run with no file written for DAYS (default 2) days:
#  - checkpoints/rhps1/*/*.{pt,onnx} committed, unmodified and on origin/main: the local copy only. They are marked
#    skip-worktree, so git status stays clean; ckpt_get.sh brings them back. Those named in scripts/ or src/ are kept;
#  - run dirs of logs/rsl_rl/rhps1_tracking: all but the last checkpoint, params and git; every checkpoint
#    is kept if last.pt is there (wandb then holds a single one);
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
for W in wandb/run-*/; do [ -d "$W" ] && stale "$W" && del "$W"; done
echo "$(date '+%F %H:%M') disk_clean: $(df -h --output=avail,pcent / | tail -1)"
