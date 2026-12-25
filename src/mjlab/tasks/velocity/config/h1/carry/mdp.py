"""Rewards, terminations, observations and perturbations of the carry task."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.config.h1.carry.arms import MIRROR, arm_ids, stand_position
from mjlab.tasks.velocity.config.h1.carry.state import carry_state
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

SQUEEZE_FILTER = 0.2  # per step, about 0.1 s: cardboard yields under a sustained load


def nan_safe(func: Callable) -> Callable:
  """Zero in place of the NaN that a diverged environment leaves in its sensors until the
  first step after its reset."""
  if not inspect.isfunction(func):
    return func

  @functools.wraps(func)
  def wrapped(env, **params):
    return torch.nan_to_num(func(env, **params), nan=0.0, posinf=0.0, neginf=0.0)

  return wrapped


# Geometry.


def _plate_sites(env: ManagerBasedRlEnv) -> list[int]:
  names = env.scene["robot"].site_names
  return [names.index(f"{side}_forearm_face") for side in ("left", "right")]


def _box_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Where the box centre belongs between the plates, given how it was grasped."""
  robot = env.scene["robot"]
  forward = torch.zeros(env.num_envs, 3, device=env.device)
  forward[:, 0] = 1.0
  forearms = [
    robot.body_names.index(f"{side}_elbow_link_ball_hand") for side in ("left", "right")
  ]
  ahead = sum(quat_apply(robot.data.body_link_quat_w[:, i], forward) for i in forearms)
  ahead = torch.nn.functional.normalize(ahead, dim=1)
  offset = carry_state(env).offset
  target = robot.data.site_pos_w[:, _plate_sites(env)].mean(dim=1)
  target = target + ahead * offset[:, :1]
  target[:, 2] += offset[:, 2]
  return target


def _face_forces(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Force of the robot on each gripped face, along the width of the box, [n, 2]."""
  force = env.scene["forearm_box_contact"].data.force
  force = force.view(env.num_envs, 2, 2, 3).sum(dim=2)
  quat = env.scene["box"].data.root_link_quat_w[:, None].expand(-1, 2, -1)
  force = quat_apply_inverse(quat.reshape(-1, 4), force.reshape(-1, 3))
  return torch.nan_to_num(force[:, 1].abs().view(-1, 2), 0.0, 0.0, 0.0)


def _held(env: ManagerBasedRlEnv) -> torch.Tensor:
  return carry_state(env).released


# Rewards on the box.


def box_held(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
  error = env.scene["box"].data.root_link_pos_w - _box_target(env)
  return torch.exp(-torch.square(error).sum(dim=1) / std**2) * _held(env)


def box_height(env: ManagerBasedRlEnv, free: float = 0.03) -> torch.Tensor:
  """Squared height error of the box from where it was grasped, beyond `free` m."""
  everyone = torch.arange(env.num_envs, device=env.device)
  target = stand_position(env, everyone)[:, 2]
  error = (env.scene["box"].data.root_link_pos_w[:, 2] - target).abs()
  return torch.square((error - free).clamp(min=0.0)) * _held(env)


def box_upright(env: ManagerBasedRlEnv, free: float = 0.2) -> torch.Tensor:
  """Squared rotation of the box from the pelvis, beyond `free` rad."""
  pelvis = quat_conjugate(env.scene["robot"].data.root_link_quat_w)
  rotation = quat_mul(pelvis, env.scene["box"].data.root_link_quat_w)
  angle = 2 * torch.acos(rotation[:, 0].abs().clamp(max=1.0))
  return torch.square((angle - free).clamp(min=0.0)) * _held(env)


def box_slip(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared speed of the box against the plates, at the plates."""
  robot, box = env.scene["robot"].data, env.scene["box"].data
  sites = _plate_sites(env)
  arm = robot.site_pos_w[:, sites] - box.root_link_pos_w[:, None]
  spin = torch.cross(box.root_link_ang_vel_w[:, None].expand_as(arm), arm, dim=-1)
  velocity = box.root_link_lin_vel_w[:, None] + spin
  return torch.square(velocity - robot.site_lin_vel_w[:, sites]).sum(dim=(1, 2))


def box_spin(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared angular speed of the box against the plates."""
  plates = env.scene["robot"].data.site_ang_vel_w[:, _plate_sites(env)]
  box = env.scene["box"].data.root_link_ang_vel_w[:, None]
  return torch.square(box - plates).sum(dim=(1, 2))


def box_hits_body(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1 + force / 50 N when a face that is not gripped touches the robot."""
  contact = env.scene["box_body_contact"].data
  force = torch.norm(contact.force, dim=-1).sum(dim=1)
  return (contact.found > 0).any(dim=1) * (1.0 + force / 50.0)


def box_dropped(env: ManagerBasedRlEnv, max_dist: float) -> torch.Tensor:
  error = env.scene["box"].data.root_link_pos_w - _box_target(env)
  return (torch.norm(error, dim=1) > max_dist) & _held(env)


def box_crushed(env: ManagerBasedRlEnv, grace_steps: int) -> torch.Tensor:
  """A face pushed harder than its crush force. Updates the filtered squeeze, which the
  rewards read: use it once per step, as a termination."""
  state = carry_state(env)
  state.squeeze += SQUEEZE_FILTER * (_face_forces(env) - state.squeeze)
  time = env.episode_length_buf * env.step_dt
  late = time > state.release_time[:, 0] + grace_steps * env.step_dt
  state.crushed = (state.squeeze > state.crush_force).any(dim=1) & _held(env) & late
  return state.crushed


def box_lost(env: ManagerBasedRlEnv, max_dist: float) -> torch.Tensor:
  return (box_dropped(env, max_dist) | carry_state(env).crushed).float()


# Rewards on the arms.


def squeeze_near_crush(env: ManagerBasedRlEnv, start: float) -> torch.Tensor:
  """Squared share of the crush force beyond `start`."""
  state = carry_state(env)
  excess = (state.squeeze / state.crush_force - start).clamp(min=0.0)
  return torch.square(excess).sum(dim=1)


def squeeze_force(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.square(_face_forces(env).sum(dim=1) / 100.0)


def squeeze_symmetry(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared relative difference of the shoulder roll torques. Relative, or dropping the
  box would be the cheapest symmetric answer."""
  robot = env.scene["robot"]
  names = robot.actuator_names
  left, right = (
    robot.data.actuator_force[:, names.index(f"{side}_shoulder_roll_joint")]
    for side in ("left", "right")
  )
  return torch.square((left + right) / (left.abs() + right.abs() + 2.0))


def _arm_asymmetry(env: ManagerBasedRlEnv) -> torch.Tensor:
  q = env.scene["robot"].data.joint_pos[:, arm_ids(env)[0]]
  return q[:, :4] - q[:, 4:] * torch.tensor(MIRROR, device=env.device)


def _arm_deviation(env: ManagerBasedRlEnv) -> torch.Tensor:
  q = env.scene["robot"].data.joint_pos_biased[:, arm_ids(env)[0]]
  return q - carry_state(env).arm_reference


def arm_mirror(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared difference between the arms."""
  return torch.square(_arm_asymmetry(env)).sum(dim=1)


def grasp_arm_follow(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared deviation from the arm reference during the grasp: the sequence closes on
  the reference, whatever the policy adds."""
  return torch.square(_arm_deviation(env)).sum(dim=1) * ~_held(env)


def carry_arm_posture(env: ManagerBasedRlEnv, free: float = 0.15) -> torch.Tensor:
  """Squared deviation of the shoulder pitch and elbow, and asymmetry of the arms, beyond
  `free` rad once the box is held. The shoulder rolls carry the squeeze and stay free."""
  pitch_elbow = _arm_deviation(env)[:, [0, 3, 4, 7]]
  asymmetry = _arm_asymmetry(env)[:, [0, 2, 3]]
  excess = (torch.cat([pitch_elbow, asymmetry], 1).abs() - free).clamp(min=0.0)
  return torch.square(excess).sum(dim=1) * _held(env)


# Critic.


def box_privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Box and contents, for the critic only."""
  state, model = carry_state(env), env.sim.model
  box, robot = env.scene["box"], env.scene["robot"]
  body = int(box.indexing.body_ids[0])
  error = quat_apply_inverse(
    robot.data.root_link_quat_w, box.data.root_link_pos_w - _box_target(env)
  )
  return torch.cat(
    [
      model.body_mass[:, body : body + 1] / 2.0,
      model.body_ipos[:, body] / 0.04,
      state.face_stiffness / 30000.0,
      error / 0.05,
      state.face_travel / 0.05,
      state.size / 0.3,
      state.crush_force / 120.0,
      _face_forces(env) / 50.0,
      state.contents_share,
      state.contents_travel / 0.04,
    ],
    dim=1,
  )


# Perturbations, once the box is held.


class bump_when_held(mdp.apply_body_impulse):
  """`apply_body_impulse`, a cooldown after the start of the walk at the earliest."""

  def __call__(self, env: ManagerBasedRlEnv, env_ids, **params) -> None:
    waiting = ~carry_state(env).walking
    left = self._interval_time_left
    left[waiting] = left[waiting].clamp(min=self._cooldown_s[0])
    super().__call__(env, env_ids, **params)


def push_when_held(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  velocity_range: dict[str, tuple[float, float]],
  asset_cfg: SceneEntityCfg,
) -> None:
  env_ids = env_ids[carry_state(env).walking[env_ids]]
  if len(env_ids):
    mdp.push_by_setting_velocity(env, env_ids, velocity_range, asset_cfg)
