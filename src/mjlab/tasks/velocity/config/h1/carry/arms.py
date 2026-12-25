"""Arm poses and grasp sequence.

The box waits on a virtual stand. The arms open around it, close until both shoulder rolls
lag behind their targets (contact), then squeeze. The stand lets go, and the velocity
command starts. The robot does the same: the contact is found from the encoders alone.
"""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.unitree_h1.h1_constants import (
  STAND_KEYFRAME,
  get_spec_with_plates,
)
from mjlab.tasks.velocity.config.h1.carry.state import carry_state
from mjlab.utils.lab_api.math import quat_apply, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
ARM_JOINTS = tuple(f"{s}_{joint}_joint" for s in ("left", "right") for joint in JOINTS)
ROLLS = [1, 5]  # columns of the shoulder rolls in ARM_JOINTS
MIRROR = (1.0, -1.0, -1.0, 1.0)

# Left arm pose by gap between the hand plates, every 2 cm from 0 to 0.60 m: inverse
# kinematics with the plates parallel, at a constant height and distance ahead.
GAP_STEP = 0.02
LEFT_ARM_BY_GAP = (
  (-0.538, -0.206, 0.078, 0.599),
  (-0.516, -0.193, 0.071, 0.563),
  (-0.497, -0.179, 0.066, 0.530),
  (-0.478, -0.165, 0.063, 0.498),
  (-0.461, -0.151, 0.061, 0.469),
  (-0.446, -0.137, 0.060, 0.442),
  (-0.431, -0.122, 0.060, 0.417),
  (-0.417, -0.108, 0.062, 0.394),
  (-0.405, -0.093, 0.064, 0.372),
  (-0.392, -0.079, 0.066, 0.351),
  (-0.381, -0.064, 0.070, 0.333),
  (-0.372, -0.049, 0.075, 0.317),
  (-0.363, -0.034, 0.081, 0.302),
  (-0.355, -0.019, 0.087, 0.290),
  (-0.348, -0.005, 0.094, 0.279),
  (-0.341, 0.010, 0.102, 0.270),
  (-0.335, 0.025, 0.110, 0.263),
  (-0.331, 0.040, 0.119, 0.258),
  (-0.326, 0.055, 0.127, 0.254),
  (-0.323, 0.070, 0.137, 0.252),
  (-0.320, 0.085, 0.146, 0.252),
  (-0.318, 0.101, 0.156, 0.254),
  (-0.317, 0.116, 0.167, 0.258),
  (-0.316, 0.131, 0.177, 0.263),
  (-0.316, 0.146, 0.187, 0.270),
  (-0.316, 0.162, 0.198, 0.279),
  (-0.317, 0.177, 0.208, 0.289),
  (-0.319, 0.192, 0.219, 0.301),
  (-0.321, 0.208, 0.229, 0.315),
  (-0.324, 0.223, 0.239, 0.330),
  (-0.327, 0.239, 0.250, 0.347),
)
DEFAULT_GAP = 0.28  # m

# Sequence.
OPEN_START, OPEN_TIME = 0.3, 1.0  # s
OPEN_MARGIN = 0.30  # m wider than the box
FAST_CLOSING, SLOW_CLOSING = 0.2, 0.06  # m/s of gap
SLOW_MARGIN = 0.03  # m, gap over the box width where the closing slows down
CONTACT_LAG, CONTACT_TIME = 0.05, 0.1  # rad, s
SQUEEZE = 0.15  # m of gap past the contact
MAX_CLOSING = 0.20  # m inside the box width, without any contact
RELEASE_DELAY, COMMAND_DELAY = 0.2, 0.7  # s
# When the arms are open, the box is placed in the world as a person would hold it.
PLACE_ERROR = 0.04  # m
PLACE_YAW = 0.12  # rad


def carry_keyframe():
  """Standing keyframe with the arms around a box of DEFAULT_GAP."""
  left = LEFT_ARM_BY_GAP[round(DEFAULT_GAP / GAP_STEP)]
  right = tuple(q * sign for q, sign in zip(left, MIRROR, strict=True))
  pose = {
    joint: angle
    for joint, angle in STAND_KEYFRAME.joint_pos.items()
    if not re.search("shoulder|elbow", joint)
  }
  pose |= dict(zip(ARM_JOINTS, left + right, strict=True))
  return type(STAND_KEYFRAME)(
    pos=STAND_KEYFRAME.pos, joint_pos=pose, joint_vel=STAND_KEYFRAME.joint_vel
  )


@functools.cache
def plates_in_pelvis(device: str) -> torch.Tensor:
  """Middle of the hand plates in the pelvis frame, the same for every gap."""
  model = get_spec_with_plates().compile()
  data = mujoco.MjData(model)
  keyframe = carry_keyframe()
  data.qpos[:7] = (*keyframe.pos, 1.0, 0.0, 0.0, 0.0)
  for i in range(1, model.njnt):
    for pattern, angle in keyframe.joint_pos.items():
      if re.fullmatch(pattern, model.joint(i).name):
        data.qpos[model.jnt_qposadr[i]] = angle
  mujoco.mj_kinematics(model, data)
  plates = [data.site(f"{side}_forearm_face").xpos for side in ("left", "right")]
  middle = np.mean(plates, axis=0) - data.body("pelvis").xpos
  return torch.tensor(middle, device=device, dtype=torch.float32)


def arm_pose(gap: torch.Tensor) -> torch.Tensor:
  """Positions of ARM_JOINTS for each gap, [n] -> [n, 8]."""
  table = torch.tensor(LEFT_ARM_BY_GAP, device=gap.device)
  position = (gap / GAP_STEP).clamp(0.0, len(table) - 1)
  i = position.long().clamp(max=len(table) - 2)
  left = torch.lerp(table[i], table[i + 1], (position - i)[:, None])
  return torch.cat([left, left * torch.tensor(MIRROR, device=gap.device)], 1)


def walking_arms(device: str) -> torch.Tensor:
  """Positions of ARM_JOINTS in the walking keyframe, [1, 8]."""
  pose = STAND_KEYFRAME.joint_pos
  angles = [
    next(
      (angle for pattern, angle in pose.items() if re.fullmatch(pattern, joint)), 0.0
    )
    for joint in ARM_JOINTS
  ]
  return torch.tensor([angles], device=device)


def arm_ids(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Robot joints and action columns of ARM_JOINTS."""
  joints, _ = env.scene["robot"].find_joints(ARM_JOINTS, preserve_order=True)
  targets = env.action_manager.get_term("joint_pos").target_names
  columns = [targets.index(joint) for joint in ARM_JOINTS]
  return torch.tensor(joints, device=env.device), torch.tensor(
    columns, device=env.device
  )


def _set_reference(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, pose: torch.Tensor
) -> None:
  """Pose of the arms at zero action, which the joint observations are relative to."""
  joints, columns = arm_ids(env)
  rows = env_ids[:, None]
  carry_state(env).arm_reference[env_ids] = pose
  env.scene["robot"].data.default_joint_pos[rows, joints] = pose
  env.action_manager.get_term("joint_pos")._offset[rows, columns] = pose


def start_grasp(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  state = carry_state(env)
  width = state.size[env_ids, 1:2]
  state.gap[env_ids] = width + OPEN_MARGIN
  state.final_gap[env_ids] = width - MAX_CLOSING
  state.contact_time[env_ids] = 0.0
  state.release_time[env_ids] = 0.0
  for flag in (state.touched, state.released, state.walking, state.placed):
    flag[env_ids] = False
  pose = walking_arms(env.device).expand(len(env_ids), -1)
  _set_reference(env, env_ids, pose)
  joints, _ = arm_ids(env)
  env.scene["robot"].write_joint_state_to_sim(
    pose, torch.zeros_like(pose), joint_ids=joints.tolist(), env_ids=env_ids
  )


def stand_position(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Place of the box between the hand plates, following the pelvis."""
  data = env.scene["robot"].data
  offset = plates_in_pelvis(env.device) + carry_state(env).offset[env_ids]
  return data.root_link_pos_w[env_ids] + quat_apply(
    data.root_link_quat_w[env_ids], offset
  )


def grasp_step(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """One step of the grasp sequence."""
  del env_ids
  time = env.episode_length_buf * env.step_dt
  _close_arms(env, time)
  _hold_box(env, time)
  _hold_command(env, time)


def _close_arms(env: ManagerBasedRlEnv, time: torch.Tensor) -> None:
  state = carry_state(env)
  width = state.size[:, 1:2]
  closing = time >= OPEN_START + OPEN_TIME

  joints, columns = arm_ids(env)
  q = env.scene["robot"].data.joint_pos_biased[:, joints[ROLLS]]
  action = env.action_manager.get_term("joint_pos")
  lag = (action._processed_actions[:, columns[ROLLS]] - q).abs()
  pressing = (lag > CONTACT_LAG).all(dim=1) & closing
  state.contact_time[:, 0] = torch.where(
    pressing, state.contact_time[:, 0] + env.step_dt, 0.0
  )
  touching = ~state.touched & (state.contact_time[:, 0] >= CONTACT_TIME)
  state.final_gap[touching] = state.gap[touching] - SQUEEZE
  state.touched |= touching

  speed = torch.where(state.gap > width + SLOW_MARGIN, FAST_CLOSING, SLOW_CLOSING)
  gap = torch.where(closing[:, None], state.gap - speed * env.step_dt, state.gap)
  lowest = torch.where(state.touched[:, None], state.final_gap, width - MAX_CLOSING)
  state.gap = gap.maximum(lowest).maximum(width - MAX_CLOSING)

  opened = ((time - OPEN_START) / OPEN_TIME).clamp(0.0, 1.0)[:, None]
  opening = torch.lerp(
    walking_arms(env.device), arm_pose(width[:, 0] + OPEN_MARGIN), opened
  )
  pose = torch.where(closing[:, None], arm_pose(state.gap[:, 0]), opening)
  _set_reference(env, torch.arange(env.num_envs, device=env.device), pose)


def _hold_box(env: ManagerBasedRlEnv, time: torch.Tensor) -> None:
  """Keep the box on its stand until the arms have squeezed it."""
  state, data = carry_state(env), env.scene["robot"].data
  width = state.size[:, 1]
  gap, final_gap, release_time = (
    state.gap[:, 0],
    state.final_gap[:, 0],
    state.release_time,
  )
  closed = (state.touched & (gap <= final_gap + 1e-4)) | (
    gap <= width - MAX_CLOSING + 1e-4
  )
  closed &= ~state.released
  scheduled = closed & (release_time[:, 0] == 0.0)
  release_time[scheduled, 0] = time[scheduled] + RELEASE_DELAY
  state.released |= closed & (time >= release_time[:, 0])

  place = ~state.placed & ~state.released & (time >= OPEN_START + OPEN_TIME)
  place = place.nonzero().squeeze(-1)
  if len(place):
    _place_box(env, place)
  held = (~state.released).nonzero().squeeze(-1)
  if len(held):
    placed = state.placed[held, None]
    pose = torch.zeros(len(held), 13, device=env.device)
    pose[:, :3] = torch.where(placed, state.stand_pos[held], stand_position(env, held))
    pose[:, 3:7] = torch.where(
      placed, state.stand_quat[held], data.root_link_quat_w[held]
    )
    pose[:, 7:10] = data.root_link_lin_vel_w[held] * ~placed
    env.scene["box"].write_root_state_to_sim(pose, env_ids=held)


def _place_box(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  state, data = carry_state(env), env.scene["robot"].data
  quat = data.root_link_quat_w[env_ids]

  def error(bound: float) -> torch.Tensor:
    draw = torch.rand(len(env_ids), 1, device=env.device)
    return draw * 2 * bound - bound

  x, y = error(PLACE_ERROR), error(PLACE_ERROR)
  shift = quat_apply(quat, torch.cat([x, y, torch.zeros_like(x)], 1))
  state.stand_pos[env_ids] = stand_position(env, env_ids) + shift
  half_yaw = error(PLACE_YAW) / 2
  zero = torch.zeros_like(half_yaw)
  yaw = torch.cat([half_yaw.cos(), zero, zero, half_yaw.sin()], 1)
  state.stand_quat[env_ids] = quat_mul(quat, yaw)
  state.placed[env_ids] = True


def _hold_command(env: ManagerBasedRlEnv, time: torch.Tensor) -> None:
  """No velocity command until the box is held."""
  state = carry_state(env)
  command = env.command_manager.get_term("twist")
  ready = state.released & (time >= state.release_time[:, 0] + COMMAND_DELAY)
  start = (ready & ~state.walking).nonzero().squeeze(-1)
  state.walking |= ready
  waiting = (~state.walking).nonzero().squeeze(-1)
  if len(waiting):
    command.is_standing_env[waiting] = True
    command.time_left[waiting] = command.time_left[waiting].clamp(min=1.0)
  if len(start):
    command._resample(start)
