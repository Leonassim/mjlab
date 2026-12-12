#!/usr/bin/env bash
# ckpt_get.sh <name>...: bring back checkpoints/rhps1/<name> after disk_clean.sh dropped its local copy.
set -eu
cd "$HOME/mjlab-rhps1"
(
  flock 9
  for n in "$@"; do
    D=checkpoints/rhps1/$n
    git ls-files -z -- "$D" | xargs -0 git update-index --no-skip-worktree --
    git checkout -- "$D"; find "$D" -type f -exec touch {} +   # fresh mtime: kept for DAYS more
    ls "$D"
  done
) 9>logs/stairs_runs/git.lock
