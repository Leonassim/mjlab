"""G1 walking over wide steps with an accurate map: second robot for the question "how wrong can the map be". Same task as Rough, but only steps of 0 to 12 cm on 50 cm treads, a finer
height map (5 cm cells) with 1 cm of noise instead of 10, and walking speeds. The heel of the G1 is 6 cm behind its ankle (10 cm on RHPS1)."""

from __future__ import annotations

import os

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, TerrainHeightSensorCfg
from mjlab.terrains.config import flat, pyramid_stairs, pyramid_stairs_inv
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg

from .env_cfgs import unitree_g1_rough_env_cfg


RAY = 0.02  # m between the rays under the sole, from the heel to the toe


class heel_over_void:
  """Landing on a higher level with the heel outside its edge: 0 up to `free` m of sole over the void, 1 from `full`, once per landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.level = torch.full((env.num_envs, 2), 1e3, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    self.level[env_ids if env_ids is not None else slice(None)] = 1e3

  def __call__(self, env: ManagerBasedRlEnv, free: float, full: float) -> torch.Tensor:
    d, feet = env.scene["sole_scan"].data, env.scene["feet_ground_contact"]
    clear = d.heights.view(env.num_envs, 2, -1)  # rays ordered from heel to toe
    top = clear.amin(-1)
    over = (clear > top[..., None] + 0.015).float().cumprod(-1).sum(-1) * RAY
    z, land = d.frame_pos_w[:, :, 2] - top, feet.compute_first_contact(dt=env.step_dt)
    up = land & (z > self.level + 0.02)
    self.level = torch.where(feet.data.found.view(env.num_envs, 2) > 0, z, self.level)
    if up.any():
      env.extras["log"]["Metrics/heel_over_void_cm"] = 100 * over[up].mean()
    return (((over - free) / (full - free)).clamp(0, 1) * up).sum(-1)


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
  if heel := os.environ.get("G1_HEEL"):  # "free,full,weight": cost of the heel over the void (m, m, per landing at 50 Hz)
    free, full, w = (float(v) for v in heel.split(","))
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
      TerrainHeightSensorCfg(
        name="sole_scan", frame=tuple(ObjRef(type="site", name=f"{s}_foot", entity="robot") for s in ("left", "right")), ray_alignment="yaw",
        pattern=GridPatternCfg(size=(0.2, 0.0), resolution=RAY), max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,), reduction="none",
      ),
    )
    cfg.rewards["heel_over_void"] = RewardTermCfg(func=heel_over_void, weight=w, params={"free": free, "full": full})
  if "command_vel" in cfg.curriculum:
    cfg.curriculum.pop("command_vel")
  return cfg
