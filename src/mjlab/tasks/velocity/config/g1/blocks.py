"""G1 walking over wide steps with an accurate map: second robot for the question "how wrong can the map be". Same task as Rough, but only steps of 0 to 12 cm on 50 cm treads, a finer
height map (5 cm cells) with 1 cm of noise instead of 10, and walking speeds. The heel of the G1 is 6 cm behind its ankle (10 cm on RHPS1)."""

from __future__ import annotations

import os

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, TerrainHeightSensorCfg
from mjlab.terrains.config import flat, pyramid_stairs, pyramid_stairs_inv
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg

from .env_cfgs import unitree_g1_rough_env_cfg


RAY, SOLE, BACK = 0.02, 0.2, 0.06  # m: between the rays, length of the sole, rays behind the heel


class heel_over_void:
  """Landing on a higher level: length of sole outside its edge, from the heel; negative when the edge is behind the heel, seen up to 6 cm. 0 up to `free` m, 1 from `full`, once per landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.level = torch.full((env.num_envs, 2), 1e3, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    self.level[env_ids if env_ids is not None else slice(None)] = 1e3

  def __call__(self, env: ManagerBasedRlEnv, free: float, full: float) -> torch.Tensor:
    d, feet = env.scene["sole_scan"].data, env.scene["feet_ground_contact"]
    clear = d.heights.view(env.num_envs, 2, -1)  # rays ordered from behind the heel to the toe
    top = clear[..., round(BACK / RAY):].amin(-1)
    over = (clear > top[..., None] + 0.015).float().cumprod(-1).sum(-1) * RAY - BACK
    z, land = d.frame_pos_w[:, :, 2] - top, feet.compute_first_contact(dt=env.step_dt)
    up = land & (z > self.level + 0.02)
    self.level = torch.where(feet.data.found.view(env.num_envs, 2) > 0, z, self.level)
    if up.any():
      env.extras["log"]["Metrics/heel_over_void_cm"] = 100 * over[up].mean()
    return (((over - free) / (full - free)).clamp(0, 1) * up).sum(-1)


class capture_outside:
  """On one foot: capture point (centre of mass + speed / sqrt(g / height)) behind the ground that carries the sole or past its outer side, where no step of the other foot can catch the robot;
  `ahead`: also past its front, while the toe of the other foot is still behind the point. Only for slow steps: with quick ones the point passes the toe at every step and the next one catches it
  (0.22 s in the air: a cost at 58 % of the instants of a good walk, 3 % without the front). Counted from `margin` m inside, per 5 cm, up to 10 cm; nothing before control step `ramp[0]`, all
  from `ramp[1]`: the robot learns to walk first."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.com = torch.full((env.num_envs, 2), float("nan"), device=env.device)
    self.left = torch.tensor((1.0, -1.0), device=env.device)[None, :, None]  # outer side of the left and of the right foot

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    self.com[env_ids if env_ids is not None else slice(None)] = float("nan")

  def __call__(self, env: ManagerBasedRlEnv, margin: float, ahead: bool, ramp: tuple[int, int]) -> torch.Tensor:
    d, rob, n = env.scene["carry_scan"].data, env.scene["robot"].data, env.num_envs
    com = rob.data.subtree_com[:, rob.indexing.root_body_id]
    v = torch.nan_to_num((com[:, :2] - self.com) / env.step_dt)
    self.com = com[:, :2].clone()
    p, q = d.frame_pos_w, d.frame_quat_w
    fwd = torch.stack((1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2), 2 * (q[..., 1] * q[..., 2] + q[..., 0] * q[..., 3])), -1)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    out = torch.stack((-fwd[..., 1], fwd[..., 0]), -1) * self.left
    pts, far = d.hit_pos_w[..., :2].view(n, 2, -1, 2) - p[:, :, None, :2], ~(d.heights <= d.heights.amin(-1, keepdim=True) + 0.015)  # far: no ground under this part of the sole
    back = (pts * fwd[:, :, None]).sum(-1).masked_fill(far, 1e3).amin(-1)
    side = (pts * out[:, :, None]).sum(-1).masked_fill(far, -1e3).amax(-1)
    h = (com[:, None, 2] - p[..., 2]).clamp(min=0.3)
    point = com[:, None, :2] + v[:, None] / torch.sqrt(9.81 / h)[..., None] - p[..., :2]
    short = torch.maximum(back - (point * fwd).sum(-1), (point * out).sum(-1) - side)
    if ahead:
      front = torch.maximum((pts * fwd[:, :, None]).sum(-1).masked_fill(far, -1e3).amax(-1), ((p.flip(1) - p)[..., :2] * fwd).sum(-1) + SOLE / 2)  # ground under the sole, or toe of the other foot
      short = torch.maximum(short, (point * fwd).sum(-1) - front)
    on = env.scene["feet_ground_contact"].data.found.view(n, 2) > 0
    one = on & (on.sum(-1, keepdim=True) == 1)
    if one.any():
      env.extras["log"]["Metrics/capture_inside_cm"] = -100 * short[one].mean()
    share = min(max((env.common_step_counter - ramp[0]) / (ramp[1] - ramp[0]), 0.0), 1.0)
    return share * ((short + margin).clamp(0, 0.10) / 0.05 * one).sum(-1)


def step_cycle(env: ManagerBasedRlEnv, swing: float, both: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Clock of the steps: phase of the cycle (two swings of `swing` s, two double supports of `both` s), feet that should be in the air, robots asked to walk. Half of the robots start with each foot."""
  n, half = env.num_envs, swing + both
  buf = getattr(env, "episode_length_buf", None)
  t = torch.zeros(n, device=env.device) if buf is None else buf * env.step_dt
  t = (t + half * (torch.arange(n, device=env.device) % 2)) % (2 * half)
  walk = env.command_manager.get_command("twist").norm(dim=-1) > 0.05
  return t / (2 * half), torch.stack((t < swing, (t >= half) & (t < half + swing)), -1) & walk[:, None], walk


def step_phase(env: ManagerBasedRlEnv, swing: float, both: float) -> torch.Tensor:
  phase, _, walk = step_cycle(env, swing, both)
  return torch.stack((torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)), -1) * walk[:, None]


def step_timing(env: ManagerBasedRlEnv, swing: float, both: float) -> torch.Tensor:
  """Share of the feet in the air or on the ground as the clock says."""
  _, up, _ = step_cycle(env, swing, both)
  sensor = env.scene["feet_ground_contact"].data
  air, one = sensor.found.view(env.num_envs, 2) == 0, sensor.last_air_time.view(env.num_envs, 2)
  env.extras["log"]["Metrics/swing_time_s"] = one[one > 0.1].mean() if (one > 0.1).any() else one.sum() * 0
  return (air == up).float().mean(-1)


class wrong_height_scan:
  """Height scan with an error kept for the whole episode, in three regimes after Miki et al. 2022: right, displaced (steps up to `far` cells off in x and y, and up to `dz` m too high or too low
  above the lowest foot), unusable (`bad` m of noise per cell). `shares`: of the first two."""

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    p, n = env.scene[cfg.params["sensor_name"]].cfg.pattern, env.num_envs
    self.nx, self.ny = (round(s / p.resolution) + 1 for s in p.size)
    self.shares, self.dz, self.far = cfg.params["shares"], cfg.params["dz"], cfg.params["far"]
    self.bad = torch.zeros(n, 1, device=env.device)
    self.ez = torch.zeros(n, 1, device=env.device)
    self.cells = torch.zeros(n, 2, dtype=torch.long, device=env.device)
    self.reset()

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    ids = env_ids if env_ids is not None else slice(None)
    r = torch.rand_like(self.ez[ids])
    off = (r >= self.shares[0]) & (r < sum(self.shares))
    self.bad[ids] = (r >= sum(self.shares)).float()
    self.ez[ids] = (2 * torch.rand_like(r) - 1) * self.dz * off
    self.cells[ids] = torch.randint(-self.far, self.far + 1, self.cells[ids].shape, device=r.device) * off

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, shares: tuple[float, float], dz: float, far: int, bad: float) -> torch.Tensor:
    del shares, dz, far
    frame, feet = env.scene[sensor_name].data.frame_pos_w[:, 0, 2:3], env.scene["foot_height_scan"].data
    ground = frame - envs_mdp.height_scan(env, sensor_name)
    dev, n = ground.device, len(ground)
    i = (torch.arange(self.nx, device=dev) + self.cells[:, :1]).clamp(0, self.nx - 1)
    j = (torch.arange(self.ny, device=dev) + self.cells[:, 1:]).clamp(0, self.ny - 1)
    ground = ground.view(n, self.ny, self.nx)[torch.arange(n, device=dev)[:, None, None], j[:, :, None], i[:, None]].flatten(1)
    low = (feet.frame_pos_w[:, :, 2] - feet.heights).amin(1, keepdim=True)
    ground = ground + self.ez * (ground > low + 0.02) + self.bad * bad * (2 * torch.rand_like(ground) - 1)
    return frame - ground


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
  if shares := os.environ.get("G1_MAP"):  # "right,displaced,cells": shares of the episodes, the rest with an unusable map; largest displacement in cells of 5 cm
    a, b, far = (float(v) for v in shares.split(","))
    scan = cfg.observations["actor"].terms["height_scan"]
    scan.func, scan.params = wrong_height_scan, {**scan.params, "shares": (a, b), "dz": 0.03, "far": int(far), "bad": 0.1}
  r = cfg.commands["twist"].ranges
  r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (-0.3, 0.8), (-0.3, 0.3), (-0.5, 0.5)
  if vx := os.environ.get("G1_VX"):  # "min,max" of the forward speed, m/s, with little sideways speed: the range of the slow steps
    r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = tuple(float(v) for v in vx.split(",")), (-0.1, 0.1), (-0.3, 0.3)  # type: ignore[assignment]
  if step := os.environ.get("G1_STEP"):  # "swing,weight": a foot stays in the air `swing` s at each step, 0.1 s on both feet in between
    swing, w = (float(v) for v in step.split(","))
    clock = {"swing": swing, "both": 0.1}
    for group in ("actor", "critic"):
      cfg.observations[group].terms["step_phase"] = ObservationTermCfg(func=step_phase, params=clock)
    cfg.rewards["step_timing"] = RewardTermCfg(func=step_timing, weight=w, params=clock)
  if heel := os.environ.get("G1_HEEL"):  # "free,full,weight": cost of the heel over the void (m, m, per landing at 50 Hz)
    free, full, w = (float(v) for v in heel.split(","))
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
      TerrainHeightSensorCfg(
        name="sole_scan", frame=tuple(ObjRef(type="site", name=f"{s}_foot", entity="robot") for s in ("left", "right")), ray_alignment="yaw",
        pattern=GridPatternCfg(size=(SOLE + BACK, 0.0), resolution=RAY, offset=(-BACK / 2, 0.0)), max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,), reduction="none",
      ),
    )
    cfg.rewards["heel_over_void"] = RewardTermCfg(func=heel_over_void, weight=w, params={"free": free, "full": full})
  if capt := os.environ.get("G1_CAPT"):  # "margin,weight": capture point at least margin m inside the ground that carries the sole, on one foot (per 5 cm and per second)
    margin, w = (float(v) for v in capt.split(","))
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
      TerrainHeightSensorCfg(
        name="carry_scan", frame=tuple(ObjRef(type="site", name=f"{s}_foot", entity="robot") for s in ("left", "right")), ray_alignment="yaw",
        pattern=GridPatternCfg(size=(SOLE, 0.05), resolution=(RAY, 0.025)), max_distance=1.0, exclude_parent_body=True, include_geom_groups=(0,), reduction="none",
      ),
    )
    cfg.rewards["capture_outside"] = RewardTermCfg(func=capture_outside, weight=w, params={"margin": margin, "ahead": float(os.environ.get("G1_STEP", "0").split(",")[0]) >= 0.5, "ramp": (48000, 96000)})  # iterations 2000 to 4000
  if "command_vel" in cfg.curriculum:
    cfg.curriculum.pop("command_vel")
  return cfg
