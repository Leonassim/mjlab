"""Velocity command of the H1 tasks."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class TurnVelocityCommand(UniformVelocityCommand):
  cfg: TurnVelocityCommandCfg  # ty: ignore[invalid-attribute-override]

  def __init__(self, cfg: TurnVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.gamepad = None
    if cfg.use_gamepad:
      from mjlab.utils.gamepad import Gamepad

      self.gamepad = Gamepad()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    draw = torch.rand(len(env_ids), device=self.device)
    ids = env_ids[draw <= self.cfg.rel_turn_envs]
    if len(ids) == 0:
      return
    fastest = min(max(map(abs, self.cfg.ranges.ang_vel_z)), self.cfg.turn_max_rate)
    rate = torch.empty(len(ids), device=self.device)
    rate.uniform_(self.cfg.turn_min_rate, fastest)
    left = torch.rand(len(ids), device=self.device) < 0.5
    self.vel_command_b[ids] = 0.0
    self.vel_command_b[ids, 2] = torch.where(left, -rate, rate)
    self.vel_command_w[ids] = self.vel_command_b[ids]
    for flag in (
      self.is_heading_env,
      self.is_world_env,
      self.is_forward_env,
      self.is_standing_env,
    ):
      flag[ids] = False

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    super()._update_command(env_ids)
    if self.gamepad is not None:
      r = self.cfg.ranges
      for axis, (stick, (low, high)) in enumerate(
        zip(self.gamepad.sticks, (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z), strict=True)
      ):
        self.vel_command_b[0, axis] = stick * high if stick > 0 else -stick * low


@dataclass(kw_only=True)
class TurnVelocityCommandCfg(UniformVelocityCommandCfg):
  """Uniform velocity commands, with a share of turns in place: drawn independently, a
  pure turn is so rare that the policy forgets how to start one."""

  rel_turn_envs: float
  turn_min_rate: float = 0.2
  turn_max_rate: float
  use_gamepad: bool = False
  """Drive the first environment with a gamepad."""

  def build(self, env: ManagerBasedRlEnv) -> TurnVelocityCommand:
    return TurnVelocityCommand(self, env)

  @classmethod
  def from_base(cls, base: UniformVelocityCommandCfg, **kw) -> TurnVelocityCommandCfg:
    return cls(**{f.name: getattr(base, f.name) for f in fields(base)}, **kw)
