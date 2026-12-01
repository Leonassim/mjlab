from mjlab.asset_zoo.robots.goldenlungs.goldenlungs_constants import (
  GOLDENLUNGS_LAYOUTS,
)
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import goldenlungs_flat_env_cfg
from .rl_cfg import goldenlungs_ppo_runner_cfg

# Straight-knee walking on flat ground, one task per hip layout (codesign):
# Mjlab-Velocity-Flat-GoldenLungs-{Raf,Khrx,Khr,Arf,ArfOut,Far}.
for _layout in GOLDENLUNGS_LAYOUTS:
  _suffix = "".join(part.capitalize() for part in _layout.split("_"))
  register_mjlab_task(
    task_id=f"Mjlab-Velocity-Flat-GoldenLungs-{_suffix}",
    env_cfg=goldenlungs_flat_env_cfg(_layout),
    play_env_cfg=goldenlungs_flat_env_cfg(_layout, play=True),
    rl_cfg=goldenlungs_ppo_runner_cfg(_layout),
    runner_cls=VelocityOnPolicyRunner,
  )
