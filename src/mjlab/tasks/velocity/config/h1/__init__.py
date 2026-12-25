from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.h1 import env_cfgs
from mjlab.tasks.velocity.config.h1.carry.env_cfg import unitree_h1_carry_env_cfg
from mjlab.tasks.velocity.config.h1.human import unitree_h1_human_env_cfg
from mjlab.tasks.velocity.config.h1.limp import unitree_h1_limp_env_cfg
from mjlab.tasks.velocity.config.h1.rl_cfg import unitree_h1_ppo_runner_cfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

for name, env_cfg in (
  ("Rough-Unitree-H1", env_cfgs.unitree_h1_rough_env_cfg),
  ("Flat-Unitree-H1", env_cfgs.unitree_h1_flat_env_cfg),
  ("Flat-Unitree-H1-Finetune", env_cfgs.unitree_h1_flat_finetune_env_cfg),
  ("Stand-Unitree-H1", env_cfgs.unitree_h1_stand_env_cfg),
  ("Blind-Unitree-H1", env_cfgs.unitree_h1_blind_env_cfg),
  ("Flat-Unitree-H1-Human", unitree_h1_human_env_cfg),
  ("Limp-Unitree-H1", unitree_h1_limp_env_cfg),
  ("Carry-Unitree-H1", unitree_h1_carry_env_cfg),
):
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-{name}",
    env_cfg=env_cfg(),
    play_env_cfg=env_cfg(play=True),
    rl_cfg=unitree_h1_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
