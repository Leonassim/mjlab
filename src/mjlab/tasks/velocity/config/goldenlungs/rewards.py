"""GoldenLungs rewards and codesign metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")


def knee_bend_excess_l2(
  env: ManagerBasedRlEnv, max_bend: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Squared knee flexion beyond `max_bend` [rad], summed over the knees.

  Free up to `max_bend`, so the legs stay almost straight without pinning the
  knees to a single angle.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(torch.clamp(q - max_bend, min=0.0)), dim=1)


def feet_too_close(
  env: ManagerBasedRlEnv, min_distance: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Horizontal distance between the two foot sites below `min_distance` [m].

  Only the sole pads collide, so the legs could pass through each other.
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]
  distance = torch.norm(feet[:, 0] - feet[:, 1], dim=-1)
  return torch.clamp(min_distance - distance, min=0.0) / min_distance


##
# Codesign metrics (no weight; episode means in the logger).
##


def _moving(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])) > 0.05


def knee_bend_walking(
  env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Mean knee flexion [rad] under a command (0 at rest)."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids].mean(dim=1)
  return q * _moving(env, command_name).float()


def mechanical_power(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
  """Positive mechanical power of the actuators [W] (negative work is not
  recovered by the servos)."""
  asset: Entity = env.scene[asset_cfg.name]
  power = asset.data.qfrc_actuator * asset.data.joint_vel
  return torch.sum(torch.clamp(power, min=0.0), dim=1)


class torque_ratio_max:
  """Largest |torque| / reference torque over the joints (stall or rated)."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene["robot"]
    _, joint_names = asset.find_joints((".*",))
    _, _, ref = resolve_matching_names_values(
      data=cfg.params["reference_torque"], list_of_strings=joint_names
    )
    self.ref = torch.tensor(ref, device=env.device, dtype=torch.float32)

  def __call__(
    self, env: ManagerBasedRlEnv, reference_torque: dict[str, float]
  ) -> torch.Tensor:
    del reference_torque  # Resolved in __init__.
    asset: Entity = env.scene["robot"]
    ratio = torch.abs(asset.data.qfrc_actuator) / self.ref
    return ratio.max(dim=1).values


def lin_vel_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Planar velocity tracking error [m/s] (base frame)."""
  asset: Entity = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return torch.norm(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2], dim=1)
