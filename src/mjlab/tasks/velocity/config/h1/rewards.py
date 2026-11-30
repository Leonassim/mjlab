"""Reward terms of the H1 velocity task (soft landings, rest posture)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


# Sole points in the foot (ankle link) frame: heel, toe, inner and outer edges,
# at the sole (sole x -0.10..0.20, y +-0.015, bottom at z -0.07).
SOLE_POINTS = (
  (-0.10, 0.0, -0.07),
  (0.20, 0.0, -0.07),
  (0.05, 0.015, -0.07),
  (0.05, -0.015, -0.07),
)


def sole_point_down_speed(asset: Entity, body_ids: list[int]) -> torch.Tensor:
  """Downward speed of the fastest sole point of each foot [B, feet] (m/s).

  The foot center can land slowly while the foot rotates: a heel can strike at
  several times the foot site speed, then the forefoot slaps down.
  """
  from mjlab.utils.lab_api.math import quat_apply

  quat = asset.data.body_link_quat_w[:, body_ids]  # [B, F, 4]
  v = asset.data.body_link_lin_vel_w[:, body_ids]  # [B, F, 3]
  w = asset.data.body_link_ang_vel_w[:, body_ids]
  pts = torch.tensor(SOLE_POINTS, device=v.device, dtype=v.dtype)  # [P, 3]
  B, F = v.shape[:2]
  r = quat_apply(
    quat[:, :, None, :].expand(B, F, len(pts), 4).reshape(-1, 4),
    pts[None, None].expand(B, F, -1, -1).reshape(-1, 3),
  ).reshape(B, F, len(pts), 3)
  vp = v[:, :, None, :] + torch.cross(w[:, :, None, :].expand_as(r), r, dim=-1)
  return torch.clamp(-vp[..., 2], min=0.0).amax(dim=-1)


class feet_landing_velocity:
  """Penalize the foot speed at touchdown: sum over landings of (v / ref)^2.

  v is the foot site speed at the last step the foot was still in the air: at
  the first contact step the contact has already braked it. The contact sensor
  slots and the sites must be in the same order.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.step_dt = env.step_dt
    self.last_air_speed: torch.Tensor | None = None
    # Start steps: the first `free_start_landings` touchdowns after the robot
    # stood still (both feet down for `rest_time` s) are free, for this term and
    # foot_slap (shared through env.start_steps): with every first step
    # paying, policies stop starting slow walks and turns from rest.
    self.rest = torch.zeros(env.num_envs, device=env.device)
    self.landings = torch.full((env.num_envs,), 1000, device=env.device)
    env.start_steps = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # ty: ignore[missing-attribute]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    if self.last_air_speed is not None:
      self.last_air_speed[ids] = 0.0
    self.rest[ids] = 0.0
    self.landings[ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    reference_speed: float,
    asset_cfg: SceneEntityCfg,
    max_speed: float | None = None,
    free_speed: float = 0.0,
    linear_slope: float = 2.0,
    free_start_landings: int = 0,
    rest_time: float = 0.5,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    in_air = contact_sensor.data.found == 0
    speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids], dim=-1)
    if asset_cfg.body_ids is not None and not isinstance(asset_cfg.body_ids, slice):
      # The faster of the foot site and the fastest sole point (heel strikes).
      speed = torch.maximum(speed, sole_point_down_speed(asset, asset_cfg.body_ids))
    if self.last_air_speed is None:
      self.last_air_speed = torch.zeros_like(speed)
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    both_down = (~in_air).all(dim=1)
    self.rest = torch.where(both_down, self.rest + self.step_dt, 0.0)
    self.landings = torch.where(self.rest > rest_time, 0, self.landings)
    self.landings = self.landings + first_contact.sum(dim=1)
    start = self.landings <= free_start_landings
    env.start_steps = start  # ty: ignore[missing-attribute]
    landing_speed = self.last_air_speed * first_contact.float()
    landing_speed = torch.where(start[:, None], 0.0, landing_speed)
    self.last_air_speed = torch.where(in_air, speed, self.last_air_speed)

    num_landings = torch.sum(first_contact.float())
    env.extras["log"]["Metrics/landing_speed_mean"] = torch.sum(
      landing_speed
    ) / torch.clamp(num_landings, min=1)
    # Landings up to free_speed are free: a cost on every step, even gentle,
    # makes standing still beat slow walking.
    x = torch.clamp(landing_speed - free_speed, min=0.0) / reference_speed
    if max_speed is None:
      return torch.sum(torch.square(x), dim=1)
    # Quadratic up to max_speed, then linear with slope `linear_slope` per
    # reference speed: a hard cap leaves no gradient above it, a pure square
    # explodes on recovery steps after pushes.
    c = (max_speed - free_speed) / reference_speed
    cost = torch.where(x <= c, torch.square(x), c * c + linear_slope * (x - c))
    return torch.sum(cost, dim=1)


def foot_slap(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  free_speed: float,
  reference_speed: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize sole points still moving down while the foot is on the ground:
  sum over feet in contact of ((v_down - free) / ref)^2, v_down the fastest
  sole point. A heel strike followed by the forefoot slapping down pays; a
  push-off (points lifting) does not."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = sensor.data.found > 0
  assert isinstance(asset_cfg.body_ids, list)
  v_down = sole_point_down_speed(asset, asset_cfg.body_ids)
  x = torch.clamp(v_down - free_speed, min=0.0) / reference_speed
  slap = torch.where(in_contact, x, 0.0)
  start = getattr(env, "start_steps", None)
  if start is not None:
    slap = torch.where(start[:, None], 0.0, slap)
  env.extras["log"]["Metrics/foot_slap_speed_max"] = torch.where(
    in_contact, v_down, 0.0
  ).max()
  return torch.sum(torch.square(slap), dim=1)


def stuck_under_command(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  max_double_support: float,
) -> torch.Tensor:
  """1 while a motion is commanded but both feet have been on the ground for
  more than `max_double_support` s.

  Deterministic policies can stay planted under slow commands from rest that
  the stochastic training policy, kicked by its exploration noise, does start:
  nothing pays for the standing itself.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact_time = sensor.data.current_contact_time
  assert contact_time is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None
  total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  stuck = (contact_time.min(dim=1).values > max_double_support) & (
    total > command_threshold
  )
  env.extras["log"]["Metrics/stuck_under_command"] = stuck.float().mean()
  return stuck.float()


def pelvis_vertical_speed_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, free_speed: float = 0.0
) -> torch.Tensor:
  """Squared vertical speed of the root (pelvis).

  Soft foot landings do not prevent the body from falling onto the new stance
  leg (high sole loads at slow touchdowns): this term smooths the body's
  vertical motion, hence the weight acceptance.
  """
  asset: Entity = env.scene[asset_cfg.name]
  vz = torch.abs(asset.data.root_link_lin_vel_w[:, 2])
  return torch.square(torch.clamp(vz - free_speed, min=0.0))


class sole_force_above:
  """Penalize the stance load of each sole above a free band:
  sum over feet of ((F / body weight - free_bw)+)^2.

  F is the vertical sole force averaged over the policy step (the sensor's
  substep history, 20 ms). It targets the body bouncing on the stance leg in
  mid-stance; the touchdown step itself is excluded, the landing speed term
  covers it.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    body_mass = env.sim.mj_model.body_subtreemass[asset.indexing.root_body_id]
    self.body_weight = float(body_mass) * 9.81
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    free_bw: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    del asset_cfg  # Used in __init__.
    sensor: ContactSensor = env.scene[sensor_name]
    hist = sensor.data.force_history
    assert hist is not None, "the contact sensor needs history_length > 0"
    load = torch.abs(hist[..., 2]).mean(dim=-1) / self.body_weight  # [B, feet]
    touchdown = sensor.compute_first_contact(dt=self.step_dt)
    load = torch.where(touchdown, 0.0, load)
    env.extras["log"]["Metrics/sole_load_max_bw"] = load.max()
    env.extras["log"]["Metrics/sole_load_over_fraction"] = (
      (load > free_bw).float().mean()
    )
    return torch.sum(torch.square(torch.clamp(load - free_bw, min=0.0)), dim=1)


class torque_above_rated:
  """Penalize torque above the continuous rating: sum_j ((|tau_j| / rated_j - 1)+)^2.

  The peak torque is the actuator limit, but the motors heat up above their
  continuous torque, so the policy pays for every moment it spends there.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    _, _, rated = resolve_matching_names_values(
      data=cfg.params["rated_torque"], list_of_strings=joint_names
    )
    self.rated = torch.tensor(rated, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    rated_torque: dict[str, float],
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    del rated_torque  # Resolved in __init__.
    asset: Entity = env.scene[asset_cfg.name]
    ratio = torch.abs(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]) / self.rated
    excess = torch.clamp(ratio - 1.0, min=0.0)
    env.extras["log"]["Metrics/torque_over_rated_fraction"] = (
      (excess > 0).float().mean()
    )
    env.extras["log"]["Metrics/torque_rated_ratio_max"] = ratio.max()
    return torch.sum(torch.square(excess), dim=1)


def joint_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  moving_scale: float,
) -> torch.Tensor:
  """Squared deviation of the joints from their default position.

  Unlike the posture reward (an exponential kernel), the pull back does not
  vanish far from the default, where the kernel has already given up.

  Scaled by `moving_scale` under a command above `command_threshold`: the arm
  swing balances the body at each step, and a full weight while walking slows
  the gait down.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  cost = torch.sum(torch.square(q - q0), dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return cost * torch.where(moving > command_threshold, moving_scale, 1.0)


_ROBOT_CFG = SceneEntityCfg("robot")


def track_yaw_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Angular velocity tracking, roll and pitch rates counted only at rest.

  Under a command, only the yaw rate is tracked: walking rocks the pelvis, and
  counting its roll and pitch rates (as mdp.track_angular_velocity does) taxes
  the first steps enough that the robot may never leave standing. At rest
  (command at or below `command_threshold`) they count again: without them the
  robot learns to step in place at zero command.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  w = asset.data.root_link_ang_vel_b
  error = torch.square(command[:, 2] - w[:, 2])
  total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  at_rest = (total <= command_threshold).float()
  error = error + at_rest * torch.sum(torch.square(w[:, :2]), dim=1)
  return torch.exp(-error / std**2)


def feet_air_at_rest(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """Number of feet off the ground while the command is at or below a threshold.

  Stand still at zero or tiny commands: without it the robot keeps stepping in
  place after a stop or a push. A few recovery steps after a push cost little
  next to a fall; stepping continuously costs all the time.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_air = (sensor.data.found == 0).float().sum(dim=1)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  at_rest = (total <= command_threshold).float()
  env.extras["log"]["Metrics/feet_air_at_rest"] = (in_air * at_rest).sum() / (
    at_rest.sum().clamp(min=1.0)
  )
  return in_air * at_rest


def _unsupported(env: ManagerBasedRlEnv, max_support: float) -> torch.Tensor:
  """1 where the gantry carries less than `max_support` of the weight (or there
  is no gantry), else 0."""
  support = getattr(env, "crane_support", None)
  if support is None:
    return torch.ones(env.num_envs, device=env.device)
  return (support < max_support).float()


def feet_air_unsupported(
  env: ManagerBasedRlEnv, sensor_name: str, max_support: float = 0.3
) -> torch.Tensor:
  """Feet off the ground while the robot stands on its own (standing task):
  hanging from the gantry the feet are off the ground whatever the policy does."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_air = (sensor.data.found == 0).float().sum(dim=1)
  return in_air * _unsupported(env, max_support)


def pelvis_vertical_speed_unsupported(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  free_speed: float = 0.0,
  max_support: float = 0.3,
) -> torch.Tensor:
  """pelvis_vertical_speed_l2 while the robot stands on its own: the gantry sets
  the vertical speed while it carries the robot."""
  cost = pelvis_vertical_speed_l2(env, asset_cfg, free_speed)
  return cost * _unsupported(env, max_support)


class com_over_feet:
  """exp(-d^2 / std^2), d the horizontal distance from the whole-body centre of
  mass to the middle of the two feet, while standing still on both feet (command
  at or below a threshold, both feet on the ground, the gantry carrying less
  than `max_support`). Upright is not enough: the torso can be vertical with
  the centre of mass ahead of the feet, the ankles then near their limit and
  any lean ends in a step. This rewards staying centred, ankle margin kept."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self._site_ids, _ = asset.find_sites(cfg.params["site_names"])
    self._body_ids = asset.indexing.body_ids

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    site_names: tuple[str, ...],
    sensor_name: str,
    command_name: str,
    command_threshold: float,
    std: float,
    max_support: float = 0.3,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    mass = env.sim.model.body_mass[:, self._body_ids]  # [B, N], randomized
    com = (mass.unsqueeze(-1) * asset.data.body_com_pos_w).sum(1) / mass.sum(
      1, keepdim=True
    )
    feet = asset.data.site_pos_w[:, self._site_ids].mean(1)
    d2 = torch.sum(torch.square(com[:, :2] - feet[:, :2]), dim=1)
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    both_down = (sensor.data.found > 0).all(dim=1).float()
    command = env.command_manager.get_command(command_name)
    assert command is not None
    total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    gate = both_down * (total <= command_threshold).float()
    gate = gate * _unsupported(env, max_support)
    env.extras["log"]["Metrics/com_feet_dist_at_rest"] = (
      torch.sqrt(d2) * gate
    ).sum() / gate.sum().clamp(min=1.0)
    return torch.exp(-d2 / std**2) * gate


class com_still_at_rest:
  """exp(-v^2 / std^2), v the horizontal speed of the whole-body centre of mass,
  while standing still on both feet (same gate as com_over_feet). The velocity
  tracking kernel is flat for slow drifts (std^2 0.1: 0.996 at 2 cm/s), so a
  slow lean or a creeping forward drift at zero command costs nothing there;
  this kernel is 0.64 at 2 cm/s."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg, env

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str,
    command_name: str,
    command_threshold: float,
    std: float,
    max_support: float = 0.3,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    mass = env.sim.model.body_mass[:, asset.indexing.body_ids]
    vel = (mass.unsqueeze(-1) * asset.data.body_com_lin_vel_w).sum(1) / mass.sum(
      1, keepdim=True
    )
    v2 = torch.sum(torch.square(vel[:, :2]), dim=1)
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    both_down = (sensor.data.found > 0).all(dim=1).float()
    command = env.command_manager.get_command(command_name)
    assert command is not None
    total = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    gate = both_down * (total <= command_threshold).float()
    gate = gate * _unsupported(env, max_support)
    env.extras["log"]["Metrics/com_speed_at_rest"] = (
      torch.sqrt(v2) * gate
    ).sum() / gate.sum().clamp(min=1.0)
    return torch.exp(-v2 / std**2) * gate


class mirror_asymmetry_l2:
  """Squared left/right asymmetry of the joint positions: sum over the mirrored
  pairs of (q_left - sign * q_right)^2, sign -1 for the roll and yaw joints
  (mirrored axes), +1 for the pitch joints. The posture terms pull each joint to
  the default pose but are nearly flat for a few degrees off; s6 stood with
  both arms rolled 6 deg to the same side (10-14 deg asymmetry) and one foot
  5 deg ahead, on the robot as in the replica."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    names = asset.joint_names
    left, right, sign = [], [], []
    for i, n in enumerate(names):
      if not n.startswith("left_"):
        continue
      left.append(i)
      right.append(names.index("right_" + n[len("left_") :]))
      sign.append(-1.0 if ("_roll_" in n or "_yaw_" in n) else 1.0)
    self._left = torch.tensor(left, device=env.device)
    self._right = torch.tensor(right, device=env.device)
    self._sign = torch.tensor(sign, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos
    diff = q[:, self._left] - self._sign * q[:, self._right]
    return torch.sum(torch.square(diff), dim=1)
