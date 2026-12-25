"""Reward terms of the human-like gait of the H1.

The feet are ordered (left, right), in the contact sensor and in every joint, body or site
list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.config.h1.rewards import (
  ROBOT,
  SOLE_POINTS,
  feet_on_ground,
  get_command,
  is_moving,
  log_metric,
)
from mjlab.tasks.velocity.mdp import feet_air_time
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _interpolate(env: ManagerBasedRlEnv, stages: list[tuple[int, float]]) -> float:
  """Value at the current step, linear between the stages (step, value)."""
  steps, values = zip(*stages, strict=True)
  return float(np.interp(env.common_step_counter, steps, values))


def _is_new_episode(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf <= 1


def _time_on_ground(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.current_contact_time is not None
  return sensor.data.current_contact_time


def _landings(
  env: ManagerBasedRlEnv, sensor_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Feet that land at this step, and the duration of their last swing."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.last_air_time is not None
  return sensor.compute_first_contact(env.step_dt), sensor.data.last_air_time


class _StartTimer:
  """Seconds since the command last rose from standstill, infinite before."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.time = torch.full((env.num_envs,), torch.inf, device=env.device)
    self.was_moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def update(self, env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    moving = is_moving(env, command_name)
    self.time = torch.where(moving & ~self.was_moving, 0.0, self.time + env.step_dt)
    self.time = torch.where(_is_new_episode(env), torch.inf, self.time)
    self.was_moving = moving
    return self.time


# Speed.


class track_linear_velocity_soft_start:
  """Linear velocity tracking, with a kernel `start_std_scale` times wider for
  START_WINDOW s after a start from standstill: no need to lunge to catch up."""

  START_WINDOW = 2.5

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.timer = _StartTimer(env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    start_std_scale: float,
    asset_cfg: SceneEntityCfg = ROBOT,
  ) -> torch.Tensor:
    velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b
    command = get_command(env, command_name)[:, :2]
    error = torch.square(command - velocity[:, :2]).sum(dim=1)
    error = error + torch.square(velocity[:, 2])
    starting = self.timer.update(env, command_name) < self.START_WINDOW
    return torch.exp(-error / torch.where(starting, std * start_std_scale, std) ** 2)


def track_lateral_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = ROBOT,
) -> torch.Tensor:
  """Tracking of the sideways commands alone."""
  command = get_command(env, command_name)[:, 1]
  velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 1]
  return torch.exp(-torch.square(command - velocity) / std**2) * (command.abs() > 0.05)


def track_backward(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = ROBOT,
) -> torch.Tensor:
  """Tracking of the backward commands alone."""
  command = get_command(env, command_name)[:, 0]
  velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
  return torch.exp(-torch.square(command - velocity) / std**2) * (command < -0.05)


class pelvis_forward_accel:
  """Squared forward acceleration of the pelvis above `max_accel`."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg, env
    self.last_speed: torch.Tensor | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    max_accel: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = ROBOT,
  ) -> torch.Tensor:
    speed = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0].clone()
    last = speed if self.last_speed is None else self.last_speed
    self.last_speed = speed
    accel = torch.where(_is_new_episode(env), 0.0, (speed - last) / env.step_dt)
    excess = torch.clamp(accel.abs() - max_accel, min=0.0)
    return torch.square(excess) * is_moving(env, command_name, command_threshold)


# Starts.


class start_accel:
  """Squared acceleration above `max_accel` for WINDOW s after a start from standstill,
  on the speed low-passed over TIME_CONSTANT s, without the surges of each step."""

  WINDOW = 2.5
  TIME_CONSTANT = 0.25

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.speed: torch.Tensor | None = None
    self.timer = _StartTimer(env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    max_accel: list[tuple[int, float]],
    asset_cfg: SceneEntityCfg = ROBOT,
  ) -> torch.Tensor:
    velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
    speed = torch.norm(velocity, dim=1)
    last = speed if self.speed is None else self.speed
    filtered = last + env.step_dt / self.TIME_CONSTANT * (speed - last)
    new_episode = _is_new_episode(env)
    self.speed = torch.where(new_episode, speed, filtered)
    accel = ((self.speed - last) / env.step_dt).abs()
    excess = torch.clamp(accel - _interpolate(env, max_accel), min=0.0)
    starting = self.timer.update(env, command_name) < self.WINDOW
    return torch.square(excess) * (starting & ~new_episode)


class gait_start:
  """Cost of a bad first step after a command from rest.

  - lifting a foot before `min_delay`: the share not waited;
  - not lifting any after `max_delay`: 1 per second;
  - a first swing under `min_swing`: the missing share.
  """

  IDLE, WAIT, SWING = 0, 1, 2

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    n, device = env.num_envs, env.device
    self.phase = torch.zeros(n, dtype=torch.long, device=device)
    self.time = torch.zeros(n, device=device)
    self.lift_time = torch.zeros(n, device=device)
    self.was_moving = torch.zeros(n, dtype=torch.bool, device=device)
    self.had_contact = torch.ones(n, 2, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.phase[ids] = self.IDLE
    self.time[ids] = 0.0
    self.was_moving[ids] = False
    self.had_contact[ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float,
    min_delay: float,
    max_delay: float,
    min_swing: float,
  ) -> torch.Tensor:
    contact = feet_on_ground(env, sensor_name)
    moving = is_moving(env, command_name, command_threshold)
    onset = moving & ~self.was_moving
    self.time = torch.where(onset, 0.0, self.time + env.step_dt)
    self.phase = torch.where(onset, self.WAIT, self.phase)
    self.phase = torch.where(moving, self.phase, self.IDLE)

    lifted = (self.had_contact & ~contact).any(dim=1)
    landed = (~self.had_contact & contact).any(dim=1)
    waiting = self.phase == self.WAIT
    first_lift = waiting & lifted
    self.lift_time = torch.where(first_lift, self.time, self.lift_time)
    self.phase = torch.where(first_lift, self.SWING, self.phase)
    swing = self.time - self.lift_time
    first_landing = (self.phase == self.SWING) & landed & (swing > env.step_dt)
    self.phase = torch.where(first_landing, self.IDLE, self.phase)
    self.was_moving, self.had_contact = moving, contact

    if first_lift.any():
      log_metric(env, "first_lift_delay", self.time[first_lift].mean())
    if first_landing.any():
      log_metric(env, "first_swing", swing[first_landing].mean())
    early = torch.clamp(1.0 - self.time / min_delay, min=0.0) * first_lift
    short = torch.clamp(1.0 - swing / min_swing, min=0.0) * first_landing
    late = waiting & ~lifted & (self.time > max_delay)
    return (early + short) / env.step_dt + late


# Steps.


def feet_air_time_scheduled(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  stages: list[tuple[int, float, float]],
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """`feet_air_time` with a window that follows the stages (step, shortest, longest):
  long swings asked from the start keep the first steps from forming."""
  shortest = _interpolate(env, [(step, low) for step, low, _ in stages])
  longest = _interpolate(env, [(step, high) for step, _, high in stages])
  return feet_air_time(
    env, sensor_name, shortest, longest, command_name, command_threshold
  )


def long_swing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_swing: float,
  max_bonus: float,
  track_std: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg = ROBOT,
) -> torch.Tensor:
  """At each landing, the swing time beyond `min_swing`, paid as far as the command is
  followed."""
  first, swing = _landings(env, sensor_name)
  bonus = (first * torch.clamp(swing - min_swing, 0.0, max_bonus)).sum(dim=1)
  velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
  error = torch.square(get_command(env, command_name)[:, :2] - velocity).sum(dim=1)
  bonus = bonus * torch.exp(-error / track_std**2)
  return bonus * is_moving(env, command_name, command_threshold)


def short_swing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_swing: float,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """At each landing, the swing time missing to `min_swing`."""
  first, swing = _landings(env, sensor_name)
  missing = (first * torch.clamp(min_swing - swing, min=0.0)).sum(dim=1)
  return missing * is_moving(env, command_name, command_threshold)


def step_length(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  coef: float,
  exponent: float,
  std: float,
  min_speed: float,
  command_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Human step length for the commanded speed, L = coef * v^exponent (Grieve 1968).

  Each landing pays its length times a kernel on the target. The lengths add up to the
  distance walked, so more steps do not pay more.
  """
  asset: Entity = env.scene[asset_cfg.name]
  first, _ = _landings(env, sensor_name)
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids]
  heading = yaw_quat(asset.data.root_link_quat_w)
  left_ahead = quat_apply_inverse(heading, feet[:, 0] - feet[:, 1])[:, 0]
  length = torch.stack([left_ahead, -left_ahead], dim=1)
  speed = get_command(env, command_name)[:, 0]
  target = coef * speed.clamp(min=min_speed) ** exponent
  kernel = torch.exp(-torch.square(length - target[:, None]) / std**2)
  return (first * kernel * length.clamp(min=0.0)).sum(dim=1) * (speed > min_speed)


def double_support(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  window: float,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  """1 while both feet are down, for `window` s after a landing: shuffling pays no
  more."""
  recent = _time_on_ground(env, sensor_name).min(dim=1).values < window
  both = feet_on_ground(env, sensor_name).all(dim=1) & recent
  return (both & is_moving(env, command_name, command_threshold)).float()


def swing_rise_speed(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_speed: float,
  command_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Squared upward speed of the swing foot above `max_speed`."""
  air = ~feet_on_ground(env, sensor_name)
  vz = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
  excess = torch.square(torch.clamp(vz - max_speed, min=0.0)) * air
  return excess.sum(dim=1) * is_moving(env, command_name)


# Foot roll.


def _foot_pitch(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Pitch of each foot in the world, positive with the toe down."""
  quat = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids]
  forward = torch.zeros(*quat.shape[:-1], 3, device=quat.device)
  forward[..., 0] = 1.0
  forward = quat_apply(quat.reshape(-1, 4), forward.reshape(-1, 3))
  return torch.asin(torch.clamp(-forward[:, 2], -1.0, 1.0)).reshape(quat.shape[:-1])


def heel_strike(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  angle: float,
  window: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Toe-up pitch of each foot, up to `angle`, for `window` s after it lands."""
  time = _time_on_ground(env, sensor_name)
  toe_up = torch.clamp(-_foot_pitch(env, asset_cfg) / angle, 0.0, 1.0)
  reward = (toe_up * (time > 0) * (time < window)).sum(dim=1)
  return reward * is_moving(env, command_name, command_threshold)


def toe_off(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  angle: float,
  window: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Toe-down pitch of each foot, up to `angle`, for `window` s after it lifts off."""
  sensor: ContactSensor = env.scene[sensor_name]
  time = sensor.data.current_air_time
  assert time is not None
  toe_down = torch.clamp(_foot_pitch(env, asset_cfg) / angle, 0.0, 1.0)
  reward = (toe_down * (time > 0) * (time < window)).sum(dim=1)
  return reward * is_moving(env, command_name, command_threshold)


def heel_rise(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  rise: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Number of feet rolling over the toe at the end of stance: heel more than `rise` m
  above the floor, toe within 5 mm of it."""
  data = env.scene[asset_cfg.name].data
  quat = data.body_link_quat_w[:, asset_cfg.body_ids]
  height = data.body_link_pos_w[:, asset_cfg.body_ids, 2]
  heel, toe = (
    height + quat_apply(quat.reshape(-1, 4), point)[:, 2].reshape(height.shape)
    for point in torch.tensor(SOLE_POINTS[:2], device=quat.device)[:, None].expand(
      -1, height.numel(), -1
    )
  )
  rolling = feet_on_ground(env, sensor_name) & (heel > rise) & (toe < 0.005)
  return rolling.sum(dim=1) * is_moving(env, command_name, command_threshold)


# Legs and trunk.


def knee_extended_touchdown(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  window: float,
  bent: float,
  straight: float,
  command_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """How straight each knee is, from 0 at `bent` to 1 at `straight`, for `window` s after
  the foot lands."""
  time = _time_on_ground(env, sensor_name)
  knee = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  extension = torch.clamp((bent - knee) / (bent - straight), 0.0, 1.0)
  reward = (extension * (time > 0) * (time < window)).sum(dim=1)
  return reward * is_moving(env, command_name)


class loading_flexion:
  """Knee flexion added since the landing, up to `target`, between `t0` and `t1` s after
  it: the knee absorbs the weight."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg, env
    self.landing_knee: torch.Tensor | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target: float,
    t0: float,
    t1: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    time = _time_on_ground(env, sensor_name)
    knee = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    landing = (time > 0) & (time <= 1.5 * env.step_dt)
    last = knee if self.landing_knee is None else self.landing_knee
    self.landing_knee = torch.where(landing, knee, last)
    flexion = torch.clamp((knee - self.landing_knee) / target, 0.0, 1.0)
    reward = (flexion * (time > t0) * (time < t1)).sum(dim=1)
    return reward * is_moving(env, command_name)


# Hip and knee flexion [deg] of a human over the gait cycle, which starts at the heel
# strike (Winter, Perry).
CYCLE = (0.0, 0.10, 0.15, 0.30, 0.40, 0.50, 0.60, 0.72, 0.85, 1.0)
HUMAN_KNEE = (5, 15, 18, 8, 5, 10, 38, 62, 35, 5)
HUMAN_HIP = (30, 28, 25, 12, 2, -8, 0, 22, 33, 30)


class human_joint_profile:
  """Hip and knee pitch following the human curves over the cycle of each leg.

  The phase is the time since the last landing over the duration of the previous stride,
  so the policy keeps its own cadence. Hip flexion is `hip_offset` minus the hip pitch.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.cycle = torch.tensor(CYCLE, device=env.device)
    self.curves = torch.deg2rad(
      torch.tensor([HUMAN_HIP, HUMAN_KNEE], device=env.device, dtype=torch.float32)
    )

  def _human(self, phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    i = torch.searchsorted(self.cycle, phase.contiguous()) - 1
    i = i.clamp(0, len(CYCLE) - 2)
    share = (phase - self.cycle[i]) / (self.cycle[i + 1] - self.cycle[i])
    hip, knee = (c[i] + (c[i + 1] - c[i]) * share for c in self.curves)
    return hip, knee

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    std: float,
    hip_offset: float,
    knee_weight: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    data = env.scene[sensor_name].data
    stride = torch.clamp(data.last_contact_time + data.last_air_time, 0.6, 2.0)
    since_landing = torch.where(
      data.current_contact_time > 0,
      data.current_contact_time,
      data.last_contact_time + data.current_air_time,
    )
    human_hip, human_knee = self._human(torch.clamp(since_landing / stride, 0.0, 1.0))
    q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    hip, knee = hip_offset - q[:, [0, 2]], q[:, [1, 3]]
    error = torch.square(hip - human_hip) + knee_weight * torch.square(
      knee - human_knee
    )
    return torch.exp(-error / std**2).mean(dim=1) * is_moving(env, command_name)


def arm_swing(
  env: ManagerBasedRlEnv,
  gain: float,
  std: float,
  hip_speed_full: float,
  command_name: str,
  command_threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Shoulder pitch rates opposite to the ones of the hips, paid in proportion to the
  speed of the hips so that standing still earns nothing."""
  velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  left_hip, right_hip, left_shoulder, right_shoulder = velocity.unbind(dim=1)
  swing = (left_hip - right_hip) / 2
  error = torch.square(left_shoulder + gain * swing)
  error = error + torch.square(right_shoulder - gain * swing)
  share = torch.clamp(2 * swing.abs() / hip_speed_full, 0.0, 1.0)
  reward = torch.exp(-error / std**2) * share
  return reward * is_moving(env, command_name, command_threshold)


def torso_twist(
  env: ManagerBasedRlEnv,
  command_name: str,
  lateral_gain: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Squared torso yaw, up to (1 + `lateral_gain`) times more under sideways and turning
  commands."""
  yaw = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
  command = get_command(env, command_name).abs()
  sideways = torch.clamp(command[:, 1] / 0.2 + command[:, 2] / 0.5, max=1.0)
  cost = torch.square(yaw) * (1.0 + lateral_gain * sideways)
  return cost * is_moving(env, command_name)
