#!/usr/bin/env bash
# run_cleanup.sh <log> <run> [keep]: once a run has ended (and its checkpoints are pushed), free the disk: delete its
# local wandb dir (already synced), videos, ONNX, tfevents and every checkpoint but <keep> (no <keep>: the whole run
# dir), then the train log. Called by tsc_rtx.sh after the handoff and by level_watch.sh at the end of the run.
set -u
LOG=$1; RUN=$2; KEEP=${3:-}
cd "$HOME/mjlab-rhps1"; R=logs/rsl_rl/rhps1_tracking/$RUN
W=$(grep -m1 -oE "wandb/run-[0-9]{8}_[0-9]{6}-[a-z0-9]+" "$LOG" 2>/dev/null)
[ -n "$W" ] && rm -rf "wandb/${W#wandb/}"
if [ -n "$KEEP" ]; then
  # last.pt: wandb holds a single checkpoint of this run, so every local model is kept.
  ALL=(); [ -e "$R/last.pt" ] && ALL=(! -name "model_*.pt" ! -name last.pt)
  find "$R" -mindepth 1 -maxdepth 1 ! -name "$KEEP" ! -name params ! -name git "${ALL[@]}" -exec rm -rf {} +
else rm -rf "$R"; fi
rm -f "$LOG"
