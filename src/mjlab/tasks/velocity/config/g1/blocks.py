"""G1 walking over wide steps with an accurate map: second robot for the question "how wrong can the map be". Same task as Rough, but only steps of 0 to 12 cm on 50 cm treads, a finer
height map (5 cm cells) with 1 cm of noise instead of 10, and walking speeds. The heel of the G1 is 6 cm behind its ankle (10 cm on RHPS1)."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import GridPatternCfg
from mjlab.terrains.config import flat, pyramid_stairs, pyramid_stairs_inv
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg

from .env_cfgs import unitree_g1_rough_env_cfg


def unitree_g1_blocks_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_rough_env_cfg(play=play)
  steps = dict(step_height_range=(0.0, 0.12), step_width=0.5, platform_width=1.5, border_width=0.5)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20, curriculum=not play, add_lights=True,
    sub_terrains={"flat": flat(proportion=0.2), "up": pyramid_stairs(proportion=0.4, **steps), "down": pyramid_stairs_inv(proportion=0.4, **steps)},
  )
  for s in cfg.scene.sensors or ():
    if s.name == "terrain_scan":
      s.pattern = GridPatternCfg(size=(1.2, 0.6), resolution=0.05)
      s.debug_vis = False
  cfg.observations["actor"].terms["height_scan"].noise = None if play else UniformNoiseCfg(n_min=-0.01, n_max=0.01)
  r = cfg.commands["twist"].ranges
  r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (-0.3, 0.8), (-0.3, 0.3), (-0.5, 0.5)
  if "command_vel" in cfg.curriculum:
    cfg.curriculum.pop("command_vel")
  return cfg
