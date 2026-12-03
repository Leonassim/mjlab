"""GoldenLungs events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.goldenlungs.backlash_actuator import (
  BacklashDcMotorActuator,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")


def randomize_backlash(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  backlash_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> None:
  """Draw each joint's gear backlash [rad, full width] uniformly in
  `backlash_range`, per env and per joint."""
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(env.device, dtype=torch.long)
  low, high = backlash_range
  for actuator in asset.actuators:
    if not isinstance(actuator, BacklashDcMotorActuator):
      continue
    n = len(actuator.target_ids)
    sample = low + (high - low) * torch.rand(len(env_ids), n, device=env.device)
    actuator.set_backlash(env_ids, sample)
