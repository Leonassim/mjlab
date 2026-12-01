from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_h1_blind_env_cfg,
  unitree_h1_flat_env_cfg,
  unitree_h1_flat_finetune_env_cfg,
  unitree_h1_rough_env_cfg,
  unitree_h1_stand_env_cfg,
)
from .rl_cfg import unitree_h1_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Unitree-H1",
  env_cfg=unitree_h1_rough_env_cfg(),
  play_env_cfg=unitree_h1_rough_env_cfg(play=True),
  rl_cfg=unitree_h1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-H1",
  env_cfg=unitree_h1_flat_env_cfg(),
  play_env_cfg=unitree_h1_flat_env_cfg(play=True),
  rl_cfg=unitree_h1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Resume a trained Flat policy with the curricula at their final stage.
register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Unitree-H1-Finetune",
  env_cfg=unitree_h1_flat_finetune_env_cfg(),
  play_env_cfg=unitree_h1_flat_finetune_env_cfg(play=True),
  rl_cfg=unitree_h1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Standing on the gantry and on the floor, resumed from a Flat walking policy.
register_mjlab_task(
  task_id="Mjlab-Velocity-Stand-Unitree-H1",
  env_cfg=unitree_h1_stand_env_cfg(),
  play_env_cfg=unitree_h1_stand_env_cfg(play=True),
  rl_cfg=unitree_h1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Blind walking over loose blocks, resumed from a Flat policy.
register_mjlab_task(
  task_id="Mjlab-Velocity-Blind-Unitree-H1",
  env_cfg=unitree_h1_blind_env_cfg(),
  play_env_cfg=unitree_h1_blind_env_cfg(play=True),
  rl_cfg=unitree_h1_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
