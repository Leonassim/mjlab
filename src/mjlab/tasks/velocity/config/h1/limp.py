"""Walking of the H1 with a dead right hip roll motor: no torque, no reading.

The joint swings freely between its stops. The aim is to walk slowly to a repair spot
without falling nor hitting hard; the right foot may slide.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensorCfg, ObjRef
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.h1.commands import TurnVelocityCommandCfg
from mjlab.tasks.velocity.config.h1.env_cfgs import (
  ARM_JOINTS,
  FEET_SENSOR,
  FOOT_SITES,
  robot_joints,
  unitree_h1_flat_finetune_env_cfg,
)
from mjlab.tasks.velocity.config.h1.rewards import feet_on_ground, get_command

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

DEAD_JOINT = "right_hip_roll_joint"
LIVE_LEG_JOINTS = (
  "left_hip_.*_joint",
  "right_hip_yaw_joint",
  "right_hip_pitch_joint",
  ".*_knee_joint",
  ".*_ankle_joint",
)
STOP_SENSOR = "dead_joint_stop"
STOP_FREE, STOP_LIMIT = 50.0, 200.0  # N m


def disable_motor(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, joint_name: str
) -> None:
  del env_ids
  for actuator in env.scene["robot"].actuators:
    if joint_name in actuator.target_names:
      i = actuator.target_names.index(joint_name)
      for gain in (actuator.stiffness, actuator.damping, actuator.force_limit):
        gain[:, i] = 0.0
      return
  raise ValueError(f"no actuator on {joint_name}")


def _without_dead_joint(env: ManagerBasedRlEnv, value: torch.Tensor) -> torch.Tensor:
  value = value.clone()
  value[:, env.scene["robot"].joint_names.index(DEAD_JOINT)] = 0.0
  return value


def joint_pos_blind(env: ManagerBasedRlEnv, biased: bool = False) -> torch.Tensor:
  return _without_dead_joint(env, mdp.joint_pos_rel(env, biased=biased))


def joint_vel_blind(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _without_dead_joint(env, mdp.joint_vel_rel(env))


# Mechanical stop of the dead joint.


def record_stop_torque(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Torque in the stop, at every physics step: a hit is shorter than a policy step. The
  peak is kept in `env.stop_peak` until `hard_on_stop` reads it."""
  torque = env.scene[f"robot/{STOP_SENSOR}"].data.abs().view(env.num_envs)
  peak = getattr(env, "stop_peak", torch.zeros_like(torque))
  env.stop_peak = torch.maximum(peak, torque)  # ty: ignore[unresolved-attribute]
  return torque


def hard_on_stop(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Peak torque in the stop over the policy step, from 0 at STOP_FREE to 1 at STOP_LIMIT
  and up to 3."""
  peak = getattr(env, "stop_peak", torch.zeros(env.num_envs, device=env.device))
  env.stop_peak = torch.zeros_like(peak)  # ty: ignore[unresolved-attribute]
  env.last_stop_peak = peak  # ty: ignore[unresolved-attribute]
  return ((peak - STOP_FREE) / (STOP_LIMIT - STOP_FREE)).clamp(0.0, 3.0)


def stop_torque_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
  return getattr(env, "last_stop_peak", torch.zeros(env.num_envs, device=env.device))


def fast_into_stop(env: ManagerBasedRlEnv, margin: float = 0.05) -> torch.Tensor:
  """Squared speed of the dead joint towards a stop closer than `margin` rad. The peak
  torque depends on the unknown stiffness of the real stop, the speed does not."""
  robot = env.scene["robot"]
  joint = robot.joint_names.index(DEAD_JOINT)
  q, qd = robot.data.joint_pos[:, joint], robot.data.joint_vel[:, joint]
  low, high = robot.data.joint_pos_limits[:, joint].unbind(-1)
  towards = (-qd).clamp(min=0.0) * (q < low + margin)
  towards = towards + qd.clamp(min=0.0) * (q > high - margin)
  return towards.square().clamp(max=4.0)


# Walking.


def _share_done(
  asked: torch.Tensor, share: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Share of the asked speed done, in [-1, 1], less up to 1 for going more than 0.1 too
  fast. Zero without a command."""
  too_fast = ((share - 1.0) * asked - 0.1).clamp(min=0.0) / 0.3
  active = asked > 0.05
  return (share.clamp(-1.0, 1.0) - too_fast.clamp(max=1.0)) * active, active


def progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Speed done over speed asked, linear: the tracking kernels are flat for the first
  centimetres."""
  command = get_command(env, "twist")
  data = env.scene["robot"].data
  speed, yaw_rate = command[:, :2].norm(dim=1), command[:, 2].abs()
  along = (data.root_link_lin_vel_b[:, :2] * command[:, :2]).sum(1)
  turned = data.root_link_ang_vel_b[:, 2] * command[:, 2].sign()
  linear, walking = _share_done(speed, along / speed.clamp(min=0.05).square())
  yaw, turning = _share_done(yaw_rate, turned / yaw_rate.clamp(min=0.05))
  return (linear + yaw) / (walking.float() + turning.float()).clamp(min=1.0)


def left_foot_slip(
  env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  on_ground = feet_on_ground(env, sensor_name)[:, 0]
  return velocity.square().sum(dim=(1, 2)) * on_ground


def feet_too_wide(
  env: ManagerBasedRlEnv, widest: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Distance between the feet beyond `widest`: the legs slide apart with a free hip."""
  feet = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids, :2]
  return ((feet[:, 0] - feet[:, 1]).norm(dim=1) - widest).clamp(min=0.0)


def speed_done(env: ManagerBasedRlEnv, axis: int, sign: int) -> torch.Tensor:
  """Mean measured speed over mean asked speed, for the commands along one axis."""
  command = get_command(env, "twist")[:, axis] * sign
  data = env.scene["robot"].data
  velocity = data.root_link_ang_vel_b if axis == 2 else data.root_link_lin_vel_b
  asked = command > 0.1
  done = (velocity[:, axis] * sign * asked).sum()
  return (done / (command * asked).sum().clamp(min=1e-3)).expand(env.num_envs)


# Task.


def _set_dead_motor(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.events["dead_motor"] = EventTermCfg(
    mode="startup", func=disable_motor, params={"joint_name": DEAD_JOINT}
  )
  # The gears still rub: 0 to 3 N m.
  cfg.events["dead_joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": robot_joints(DEAD_JOINT),
      "operation": "abs",
      "ranges": (0.0, 3.0),
    },
  )
  cfg.events["dead_joint_start"] = EventTermCfg(
    mode="reset",
    func=mdp.reset_joints_by_offset,
    params={
      "position_range": (-0.2, 0.2),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": robot_joints(DEAD_JOINT),
    },
  )
  cfg.scene.sensors += (
    BuiltinSensorCfg(
      name=STOP_SENSOR,
      sensor_type="jointlimitfrc",
      obj=ObjRef(type="joint", name=DEAD_JOINT, entity="robot"),
    ),
  )
  actor = cfg.observations["actor"].terms
  actor["joint_pos"] = replace(actor["joint_pos"], func=joint_pos_blind)
  actor["joint_vel"] = replace(actor["joint_vel"], func=joint_vel_blind)


def _set_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  r = cfg.rewards
  # The trunk and the arms may lean to hold the pelvis on the right leg.
  for name in (
    "air_time",
    "angular_momentum",
    "com_over_feet",
    "foot_clearance",
    "foot_swing_height",
    "stuck_under_command",
  ):
    del r[name]
  for name, weight in {
    "pose": 0.3,
    "leg_rest_posture": -1.0,
    "arm_posture": -0.4,
    "torso_posture": -0.8,
    "landing_speed": -1.5,
  }.items():
    r[name].weight = weight
  r["pose"].params["asset_cfg"] = robot_joints(
    *LIVE_LEG_JOINTS, "torso_joint", *ARM_JOINTS
  )
  r["leg_rest_posture"].params["asset_cfg"] = robot_joints(*LIVE_LEG_JOINTS)
  r["landing_speed"].params["free_start_landings"] = 0
  r["track_linear_velocity"].params["std"] = 0.2
  r["track_angular_velocity"].params["std"] = 0.2
  r["foot_slip"].func = left_foot_slip
  r["foot_slip"].params = {
    "sensor_name": FEET_SENSOR,
    "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot",)),
  }
  r["progress"] = RewardTermCfg(func=progress, weight=4.0)
  r["fell"] = RewardTermCfg(func=mdp.is_terminated, weight=-200.0)
  r["hard_on_stop"] = RewardTermCfg(func=hard_on_stop, weight=-10.0)
  r["fast_into_stop"] = RewardTermCfg(func=fast_into_stop, weight=-5.0)
  r["feet_too_wide"] = RewardTermCfg(
    func=feet_too_wide,
    weight=-10.0,
    params={
      "widest": 0.42,
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
    },
  )
  cfg.metrics["stop_mean"] = MetricsTermCfg(func=record_stop_torque, per_substep=True)
  cfg.metrics["stop_peak"] = MetricsTermCfg(func=stop_torque_peak)
  for name, axis, sign in (
    ("fwd", 0, 1),
    ("back", 0, -1),
    ("turn_l", 2, 1),
    ("turn_r", 2, -1),
  ):
    cfg.metrics[f"done_{name}"] = MetricsTermCfg(
      func=speed_done, params={"axis": axis, "sign": sign}
    )


def unitree_h1_limp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_h1_flat_finetune_env_cfg(play=play)
  # The default contacts creep under a steady side load, real soles do not.
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 3.0

  twist = cfg.commands["twist"]
  assert isinstance(twist, TurnVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.15, 0.3)
  twist.ranges.lin_vel_y = (-0.1, 0.1)
  twist.ranges.ang_vel_z = (-0.3, 0.3)
  twist.turn_min_rate, twist.turn_max_rate = 0.12, 0.3
  twist.rel_standing_envs = 0.15
  twist.rel_turn_envs = 0.2
  if not play:
    push = cfg.events["push_robot"].params["velocity_range"]
    for axis, (low, high) in push.items():
      push[axis] = (0.6 * low, 0.6 * high)

  _set_dead_motor(cfg)
  _set_rewards(cfg)
  return cfg
