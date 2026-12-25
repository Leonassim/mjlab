"""Reward terms of the H1 tasks: soft landings, motor load, rest posture."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp import variable_posture
from mjlab.utils.lab_api.math import quat_apply
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

ROBOT = SceneEntityCfg("robot")
GRAVITY = 9.81

# Heel, toe and both edges of the sole, in the ankle link frame.
SOLE_POINTS = (
  (-0.10, 0.0, -0.07),
  (0.20, 0.0, -0.07),
  (0.05, 0.015, -0.07),
  (0.05, -0.015, -0.07),
)


def get_command(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  command = env.command_manager.get_command(name)
  assert command is not None
  return command


def is_moving(
  env: ManagerBasedRlEnv, name: str, threshold: float = 0.1
) -> torch.Tensor:
  """True where a motion is commanded, turning included."""
  command = get_command(env, name)
  return torch.norm(command[:, :2], dim=1) + command[:, 2].abs() > threshold


def feet_on_ground(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return sensor.data.found > 0


def log_metric(env: ManagerBasedRlEnv, name: str, value: torch.Tensor) -> None:
  env.extras["log"][f"Metrics/{name}"] = value


def _mean_where(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  return (value * mask).sum() / mask.sum().clamp(min=1.0)


def _capped_square(x: torch.Tensor, cap: float | None, slope: float) -> torch.Tensor:
  """x^2 up to `cap`, then linear: a pure square explodes on recovery steps."""
  if cap is None:
    return torch.square(x)
  return torch.where(x <= cap, torch.square(x), cap**2 + slope * (x - cap))


# Landings.


def sole_down_speed(asset: Entity, body_ids: list[int] | slice) -> torch.Tensor:
  """Downward speed of the fastest sole point of each foot, [B, feet]."""
  quat = asset.data.body_link_quat_w[:, body_ids]
  vel = asset.data.body_link_lin_vel_w[:, body_ids]
  omega = asset.data.body_link_ang_vel_w[:, body_ids]
  points = torch.tensor(SOLE_POINTS, device=vel.device, dtype=vel.dtype)
  shape = (*vel.shape[:2], len(points))
  arm = quat_apply(
    quat[:, :, None].expand(*shape, 4).reshape(-1, 4),
    points.expand(*shape, 3).reshape(-1, 3),
  ).reshape(*shape, 3)
  point_vel = vel[:, :, None] + torch.cross(
    omega[:, :, None].expand_as(arm), arm, dim=-1
  )
  return torch.clamp(-point_vel[..., 2], min=0.0).amax(dim=-1)


class feet_landing_velocity:
  """Cost of the foot speed at touchdown, summed over the landings.

  The speed is the one of the last step in the air: at the first contact step the
  contact has already braked the foot. The first `free_start_landings` landings after
  standing still are free, here and in `foot_slap`: a policy that pays for its first
  steps stops starting slow walks.
  """

  REST_TIME = 0.5  # s with both feet down

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    num_feet = len(cfg.params["asset_cfg"].site_names)
    self.air_speed = torch.zeros(env.num_envs, num_feet, device=env.device)
    self.rest = torch.zeros(env.num_envs, device=env.device)
    self.landings = torch.full((env.num_envs,), 1000, device=env.device)
    env.start_steps = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # ty: ignore[unresolved-attribute]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.air_speed[ids] = 0.0
    self.rest[ids] = 0.0
    self.landings[ids] = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    reference_speed: float,
    asset_cfg: SceneEntityCfg,
    max_speed: float,
    free_speed: float,
    linear_slope: float,
    free_start_landings: int,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    contact = feet_on_ground(env, sensor_name)
    first_contact = sensor.compute_first_contact(dt=env.step_dt)

    self.rest = torch.where(contact.all(dim=1), self.rest + env.step_dt, 0.0)
    self.landings = torch.where(self.rest > self.REST_TIME, 0, self.landings)
    self.landings = self.landings + first_contact.sum(dim=1)
    start = self.landings <= free_start_landings
    env.start_steps = start  # ty: ignore[unresolved-attribute]

    landing = self.air_speed * (first_contact & ~start[:, None])
    speed = torch.maximum(
      torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids], dim=-1),
      sole_down_speed(asset, asset_cfg.body_ids),
    )
    self.air_speed = torch.where(contact, self.air_speed, speed)
    log_metric(
      env, "landing_speed_mean", landing.sum() / first_contact.sum().clamp(min=1)
    )

    x = torch.clamp(landing - free_speed, min=0.0) / reference_speed
    cap = (max_speed - free_speed) / reference_speed
    return _capped_square(x, cap, linear_slope).sum(dim=1)


def foot_slap(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  free_speed: float,
  reference_speed: float,
  asset_cfg: SceneEntityCfg,
  max_speed: float | None = None,
  linear_slope: float = 2.0,
) -> torch.Tensor:
  """Cost of the sole points still moving down while the foot is on the ground, such as
  the forefoot after a heel strike."""
  down = sole_down_speed(env.scene[asset_cfg.name], asset_cfg.body_ids)
  down = down * feet_on_ground(env, sensor_name)
  log_metric(env, "foot_slap_speed_max", down.max())
  x = torch.clamp(down - free_speed, min=0.0) / reference_speed
  x = torch.where(env.start_steps[:, None], 0.0, x)  # ty: ignore[unresolved-attribute]
  cap = None if max_speed is None else (max_speed - free_speed) / reference_speed
  return _capped_square(x, cap, linear_slope).sum(dim=1)


def foot_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Squared horizontal speed of the feet on the ground, three times more at rest."""
  contact = feet_on_ground(env, sensor_name)
  velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  slip = torch.norm(velocity, dim=-1) * contact
  log_metric(env, "slip_velocity_mean", slip.sum() / contact.sum().clamp(min=1))
  moving = is_moving(env, command_name, command_threshold)
  return torch.square(slip).sum(dim=1) * torch.where(moving, 1.0, 3.0)


# Loads.


class sole_force_above:
  """Squared vertical load of each sole above `free_bw` body weights.

  The load is averaged over the policy step. The touchdown step is left to
  `feet_landing_velocity`.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    mass = env.sim.mj_model.body_subtreemass[asset.indexing.root_body_id]
    self.body_weight = float(mass) * GRAVITY

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    free_bw: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    del asset_cfg
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.force_history is not None
    load = sensor.data.force_history[..., 2].abs().mean(dim=-1) / self.body_weight
    load = torch.where(sensor.compute_first_contact(dt=env.step_dt), 0.0, load)
    log_metric(env, "sole_load_max_bw", load.max())
    log_metric(env, "sole_load_over_fraction", (load > free_bw).float().mean())
    return torch.square(torch.clamp(load - free_bw, min=0.0)).sum(dim=1)


class torque_above_rated:
  """Squared joint torque above the continuous rating of the motors."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    _, _, rated = resolve_matching_names_values(cfg.params["rated_torque"], names)
    self.rated = torch.tensor(rated, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    rated_torque: dict[str, float],
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    del rated_torque
    asset: Entity = env.scene[asset_cfg.name]
    ratio = asset.data.qfrc_actuator[:, asset_cfg.joint_ids].abs() / self.rated
    log_metric(env, "torque_over_rated_fraction", (ratio > 1.0).float().mean())
    log_metric(env, "torque_rated_ratio_max", ratio.max())
    return torch.square(torch.clamp(ratio - 1.0, min=0.0)).sum(dim=1)


def _pelvis_bounce(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, free_speed: float
) -> torch.Tensor:
  vz = env.scene[asset_cfg.name].data.root_link_lin_vel_w[:, 2]
  return torch.square(torch.clamp(vz.abs() - free_speed, min=0.0))


def pelvis_vertical_speed_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, free_speed: float
) -> torch.Tensor:
  """Squared vertical speed of the pelvis: soft landings alone do not keep the body from
  falling onto the new stance leg."""
  return _pelvis_bounce(env, asset_cfg, free_speed)


# Commands.


def track_yaw_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg = ROBOT,
) -> torch.Tensor:
  """Yaw rate tracking. The roll and pitch rates count only at rest: a gait rocks the
  pelvis, and taxing that keeps the first steps from forming."""
  omega = env.scene[asset_cfg.name].data.root_link_ang_vel_b
  error = torch.square(get_command(env, command_name)[:, 2] - omega[:, 2])
  rocking = torch.square(omega[:, :2]).sum(dim=1)
  error = error + rocking * ~is_moving(env, command_name, command_threshold)
  return torch.exp(-error / std**2)


def command_progress(
  env: ManagerBasedRlEnv, command_name: str, min_speed: float = 0.1
) -> torch.Tensor:
  """Speed along the commanded direction over the commanded speed, in [-1, 1]. Linear,
  where the tracking kernel is flat for a robot at a third of the command."""
  command = get_command(env, command_name)[:, :2]
  speed = torch.norm(command, dim=1)
  velocity = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  along = (velocity * command).sum(dim=1) / speed.clamp(min=1e-6)
  return torch.clamp(along / speed.clamp(min=min_speed), -1.0, 1.0) * (
    speed > min_speed
  )


def stuck_under_command(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  max_double_support: float,
) -> torch.Tensor:
  """1 while a motion is commanded and both feet have been down for more than
  `max_double_support` s."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.current_contact_time is not None
  planted = sensor.data.current_contact_time.min(dim=1).values > max_double_support
  stuck = (planted & is_moving(env, command_name, command_threshold)).float()
  log_metric(env, "stuck_under_command", stuck.mean())
  return stuck


def swing_foot_lift(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  height_sensor_name: str,
  target_height: float,
  command_name: str,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Height of the swing foot above the terrain, up to `target_height`, in single
  support."""
  air = ~feet_on_ground(env, sensor_name)
  height = env.scene[height_sensor_name].data.heights
  lift = (torch.clamp(height / target_height, 0.0, 1.0) * air).sum(dim=1)
  return lift * (air.sum(dim=1) == 1) * is_moving(env, command_name, command_threshold)


# Posture and rest.


class posture(variable_posture):
  """`variable_posture` with one kernel per joint: with a single one, a joint far from its
  target cancels the pull on all the others."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing: dict[str, float],
    std_walking: dict[str, float],
    std_running: dict[str, float],
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float,
    running_threshold: float,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running
    command = get_command(env, command_name)
    speed = (torch.norm(command[:, :2], dim=1) + command[:, 2].abs())[:, None]
    std = torch.where(speed < running_threshold, self.std_walking, self.std_running)
    std = torch.where(speed < walking_threshold, self.std_standing, std)
    ids = asset_cfg.joint_ids
    q = env.scene[asset_cfg.name].data.joint_pos[:, ids]
    error = torch.square(q - self.default_joint_pos[:, ids])
    return torch.exp(-error / std**2).mean(dim=1)


def joint_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  moving_scale: float,
) -> torch.Tensor:
  """Squared deviation from the default posture, scaled by `moving_scale` under a
  command. Unlike the posture kernel, it still pulls far from the default."""
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  deviation = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  moving = is_moving(env, command_name, command_threshold)
  return torch.square(deviation).sum(dim=1) * torch.where(moving, moving_scale, 1.0)


def feet_air_at_rest(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """Number of feet off the ground without a command."""
  rest = (~is_moving(env, command_name, command_threshold)).float()
  air = (~feet_on_ground(env, sensor_name)).float().sum(dim=1)
  log_metric(env, "feet_air_at_rest", _mean_where(air, rest))
  return air * rest


def _stands_alone(env: ManagerBasedRlEnv, max_support: float) -> torch.Tensor:
  """1 where the gantry, if any, carries less than `max_support` of the weight."""
  support = getattr(env, "crane_support", None)
  if support is None:
    return torch.ones(env.num_envs, device=env.device)
  return (support < max_support).float()


def feet_air_unsupported(
  env: ManagerBasedRlEnv, sensor_name: str, max_support: float
) -> torch.Tensor:
  """Number of feet off the ground while the robot carries itself."""
  air = (~feet_on_ground(env, sensor_name)).float().sum(dim=1)
  return air * _stands_alone(env, max_support)


def pelvis_vertical_speed_unsupported(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  free_speed: float,
  max_support: float,
) -> torch.Tensor:
  """`pelvis_vertical_speed_l2` while the robot carries itself."""
  return _pelvis_bounce(env, asset_cfg, free_speed) * _stands_alone(env, max_support)


def _standing_still(
  env: ManagerBasedRlEnv, sensor_name: str, command_name: str, command_threshold: float
) -> torch.Tensor:
  still = feet_on_ground(env, sensor_name).all(dim=1)
  still = still & ~is_moving(env, command_name, command_threshold)
  return still * _stands_alone(env, max_support=0.3)


def _body_mean(
  env: ManagerBasedRlEnv, asset: Entity, value: torch.Tensor
) -> torch.Tensor:
  """Mean over the bodies, weighted by their randomized masses."""
  mass = env.sim.model.body_mass[:, asset.indexing.body_ids]
  return (mass.unsqueeze(-1) * value).sum(1) / mass.sum(1, keepdim=True)


class com_over_feet:
  """Centre of mass over the middle of the feet while standing still. An upright torso is
  not enough: ahead of the feet, the ankles work near their limit."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self.site_ids, _ = asset.find_sites(cfg.params["site_names"])

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    site_names: tuple[str, ...],
    sensor_name: str,
    command_name: str,
    command_threshold: float,
    std: float,
  ) -> torch.Tensor:
    del site_names
    asset: Entity = env.scene[asset_cfg.name]
    com = _body_mean(env, asset, asset.data.body_com_pos_w)
    feet = asset.data.site_pos_w[:, self.site_ids].mean(1)
    error = torch.square(com[:, :2] - feet[:, :2]).sum(dim=1)
    gate = _standing_still(env, sensor_name, command_name, command_threshold)
    log_metric(env, "com_feet_dist_at_rest", _mean_where(error.sqrt(), gate))
    return torch.exp(-error / std**2) * gate


def com_still_at_rest(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str,
  command_name: str,
  command_threshold: float,
  std: float,
) -> torch.Tensor:
  """Centre of mass not moving while standing still. The velocity kernel is flat for a
  drift of a few cm/s."""
  asset: Entity = env.scene[asset_cfg.name]
  velocity = _body_mean(env, asset, asset.data.body_com_lin_vel_w)
  error = torch.square(velocity[:, :2]).sum(dim=1)
  gate = _standing_still(env, sensor_name, command_name, command_threshold)
  log_metric(env, "com_speed_at_rest", _mean_where(error.sqrt(), gate))
  return torch.exp(-error / std**2) * gate


class mirror_asymmetry_l2:
  """Squared left/right difference of the joint positions, roll and yaw joints
  mirrored."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    names = env.scene[cfg.params["asset_cfg"].name].joint_names
    left = [i for i, name in enumerate(names) if name.startswith("left_")]
    mirrored = [names.index(names[i].replace("left_", "right_", 1)) for i in left]
    sign = [-1.0 if "_roll_" in names[i] or "_yaw_" in names[i] else 1.0 for i in left]
    self.left = torch.tensor(left, device=env.device)
    self.right = torch.tensor(mirrored, device=env.device)
    self.sign = torch.tensor(sign, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    q = env.scene[asset_cfg.name].data.joint_pos
    return torch.square(q[:, self.left] - self.sign * q[:, self.right]).sum(dim=1)
