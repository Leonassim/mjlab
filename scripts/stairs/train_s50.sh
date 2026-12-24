#!/usr/bin/env bash
# train_s50.sh <tag> [<load_run> <load_ckpt>]: the 50 Hz stairs recipe (s50e.env), 3584 envs, wandb + 3 s clips.
#   no load:  from scratch as s50 (2026-11-14_22-21-43): entropy 0.002, ramps over 72000 env steps.
#   load:     resume as s50e (2026-11-15_10-23-12): entropy 0, ramps frozen at their end.
# 200 Hz (RHPS1_DECIMATION=2): GAMMA=0.9975 LAM=0.987 VIDEO_LEN=600 (same horizon and 3 s clips).
# s50 used entropy 0.002 for 3000 its and its std rose 1.0 -> 1.75: resume with this script after ~1000-3000 its.
set -eu
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TAG=$1; LR=${2:-}; LC=${3:-}
cd "$REPO"
stairs_env "${STAIRS_ENV:-}"   # STAIRS_ENV: another recipe file (default s50e.env)
export RHPS1_STAIRS_LVL_FILE=$RUNS/${TAG}_lvl.pt
RESUME=(); ENT=${ENT_COEF:-0.0}  # resume: ENT_COEF honoured too (velocity runs need 0.0005; default 0 as s50e)
if [ -z "$LR" ]; then
  export RHPS1_STAIRS_LAND_RAMP_OFF=0 RHPS1_STAIRS_APPROACH_OFF=0 RHPS1_STAIRS_BWC_RAMP=${RAMP:-72000} \
    RHPS1_STAIRS_SAT_T0=1.0 RHPS1_STAIRS_SAT_RAMP=${RAMP:-72000}  # RAMP: env steps (x4 at 200 Hz)
  rm -f "$RHPS1_STAIRS_LVL_FILE"; ENT=${ENT_COEF:-0.002}  # ENT_COEF=0: s50e lesson (std 1.0 -> 1.75 at 0.002)
else
  RESUME=(--agent.resume True --agent.load-run "$LR" --agent.load-checkpoint "$LC")
fi
[ -n "${DRY:-}" ] && { echo "DRY: $(env | grep -c "^RHPS1_") RHPS1 vars, LVL_MAX ${RHPS1_STAIRS_LVL_MAX:-}, env ${STAIRS_ENV:-s50e.env}, entropy $ENT, resume ${RESUME[*]:-none}, lvl $RHPS1_STAIRS_LVL_FILE, decimation $RHPS1_DECIMATION, extra ${EXTRA_ARGS:-none}"; exit 0; }
# mujoco_warp prints two lines per robot whose solver stops at its limit: 3.3 GB in 2300 its with RHPS1_SOLVER=5,10 (pr1, 2026-12-24).
SPAM="iterations limit reached - please increase|To disable the print warning:"
nohup uv run train Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start --env.scene.num-envs "${NUM_ENVS:-3584}" \
  --env.commands.motion.motion-file "$REPO/$MJLAB_MOTION_FILE" \
  --video True --video-interval 6000 --video-length "${VIDEO_LEN:-150}" "${RESUME[@]}" \
  --agent.max-iterations "${ITERS:-20000}" --agent.seed "${SEED:-11}" --agent.save-interval 250 \
  --agent.algorithm.gamma "${GAMMA:-0.99}" --agent.algorithm.lam "${LAM:-0.95}" --agent.algorithm.entropy-coef $ENT \
  --agent.clip-actions 12 ${EXTRA_ARGS:-} > >(exec grep --line-buffered -avE "$SPAM" > "$RUNS/$TAG.log") 2>&1 &   # EXTRA_ARGS: more train CLI flags
echo "$TAG PID $! log $RUNS/$TAG.log"
