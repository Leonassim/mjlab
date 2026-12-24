# common.sh: paths and recipe environment shared by the stairs scripts (sourced, bash).
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$S/../.." && pwd)
RUNS=${RHPS1_RUNS:-$REPO/logs/stairs_runs}  # launcher logs, level files, bench results
CAND=${RHPS1_CAND:-$REPO/logs/stairs_cand}  # exported ONNX candidates
RLC=${RL_CONTROLLER_DIR:-$HOME/src/rl_controller}
mkdir -p "$RUNS" "$CAND"
# Fused stateful PD actuators (src/mjlab/actuator/fd_fusion.py): 15 -> 3, same torques
# (scripts/tools/fd_fusion_check.py), 2.3x faster PPO iterations at 256 envs (2026-11-30).
export RHPS1_FUSE_ACT=${RHPS1_FUSE_ACT:-1}
# The same motors as three GPU kernels per physics step (src/mjlab/actuator/fd_warp.py, checked by scripts/learn/motor_check.sh).
export RHPS1_WARP_ACT=${RHPS1_WARP_ACT:-1}
# stairs_env [file]: export a recipe's settings (default s50e.env, the 2026-11-15 50 Hz run).
stairs_env() { set -a; RHPS1_RECIPE=$(realpath "${1:-$S/s50e.env}"); source "$RHPS1_RECIPE"; set +a; }  # RHPS1_RECIPE: named in the training sheet
