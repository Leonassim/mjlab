#!/usr/bin/env bash
# level_watch.sh <tag> <run> <recipe.env> <first> <stop_it>: every 500 its, append the stairs curriculum
# level / arrival_climb of <tag> to logs/stairs_runs/levels.txt; every 1000 its, export the ONNX
# (with the recipe env, else export fails silently), push it to checkpoints/rhps1/<tag>_<it> for
# mc_mujoco benches and keep only the last 2 checkpoints in the run dir. When the run ends (max
# iterations: the last checkpoint is <n>999, never a multiple of 500), push that last checkpoint and
# clean the run (run_cleanup.sh: keeps only that checkpoint, for a resume). Exits after <stop_it>.
set -u
TAG=$1; RUN=$2; ENVF=$3; IT=$4; STOP=$5; EVERY=${PUSH_EVERY:-1000}  # PUSH_EVERY: ONNX push period (its)
REPO=$HOME/mjlab-rhps1; cd "$REPO"
R=logs/rsl_rl/rhps1_tracking/$RUN; LOG=logs/stairs_runs/$TAG.log; OUT=logs/stairs_runs/levels.txt
m() { tac "$LOG" | grep -m1 "$1" | grep -oE "[0-9.]+$"; }
push() {  # push <it> [note]
  local D=checkpoints/rhps1/${TAG}_$1
  mkdir -p "$D"; cp "$R/model_$1.pt" "scripts/stairs/$ENVF" "$D/"
  ( source scripts/stairs/common.sh; stairs_env "scripts/stairs/$ENVF" >/dev/null 2>&1; export RHPS1_STAIRS_LVL_FILE=
    MJLAB_TASK=Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start MJLAB_LOG_ROOT=logs/rsl_rl/rhps1_tracking CUDA_VISIBLE_DEVICES="" \
      .venv/bin/python scripts/tools/export_onnx.py "$RUN" "model_$1.pt" "$D/policy.onnx" 2>&1 | grep -E "wrote|Error" )
  echo "$TAG $1 (run $RUN), recipe $ENVF.${2:-} $(tail -1 "$OUT" | cut -d: -f2-)" > "$D/README.md"
  if [ -s "$D/policy.onnx" ]; then
    ( flock 9; git pull -q --rebase origin main; git add "$D" && git commit -qm "Checkpoints: $TAG $1 with ONNX (stairs bench)" && git push -q origin main
      echo "LVL ${TAG}_$1: ONNX pushed $(git log --oneline -1)" >> "$OUT" ) 9>logs/stairs_runs/git.lock
  else echo "LVL ${TAG}_$1: ONNX export FAILED" >> "$OUT"; fi
}
while [ "$IT" -le "$STOP" ]; do
  until [ -s "$R/model_$IT.pt" ]; do
    grep -q Traceback "$LOG" && exit 1
    if grep -q "wandb: Synced" "$LOG"; then  # run finished
      L=$(ls -1v "$R"/model_*.pt | tail -1 | xargs basename); L=${L#model_}; L=${L%.pt}
      echo "LVL ${TAG}_$L: level $(m 'stairs_levels/level:') step $(m 'step_height:') climb $(m 'arrival_climb:') descend $(m 'arrival_descend:') (final)" >> "$OUT"
      push "$L" " Final checkpoint (max iterations)."
      bash scripts/stairs/run_cleanup.sh "$LOG" "$RUN" "model_$L.pt"; exit 0
    fi
    sleep 60
  done
  sleep 20
  echo "LVL ${TAG}_$IT: level $(m 'stairs_levels/level:') step $(m 'step_height:') climb $(m 'arrival_climb:') descend $(m 'arrival_descend:')" >> "$OUT"
  if [ $((IT % EVERY)) = 0 ]; then
    push "$IT"
    ls -1v "$R"/model_*.pt | head -n -2 | xargs -r rm -f
  fi
  IT=$((IT + 500))
done
