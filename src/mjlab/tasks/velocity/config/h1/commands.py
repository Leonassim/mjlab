"""Velocity command with turning-in-place episodes."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class TurnVelocityCommand(UniformVelocityCommand):
  cfg: TurnVelocityCommandCfg  # ty: ignore[incompatible-mutable-override]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    r = torch.empty(len(env_ids), device=self.device)
    turn = r.uniform_(0.0, 1.0) <= self.cfg.rel_turn_envs
    turn_ids = env_ids[turn]
    if len(turn_ids) == 0:
      return
    lo, hi = self.cfg.ranges.ang_vel_z
    top = max(abs(lo), abs(hi))
    if self.cfg.turn_max_rate is not None:
      top = min(top, self.cfg.turn_max_rate)
    rate = torch.empty(len(turn_ids), device=self.device).uniform_(
      self.cfg.turn_min_rate, top
    )
    sign = torch.where(torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0)
    self.vel_command_b[turn_ids, 0] = 0.0
    self.vel_command_b[turn_ids, 1] = 0.0
    self.vel_command_b[turn_ids, 2] = sign * rate
    # Heading, world-frame, forward-only and standing envs rewrite the command.
    self.is_heading_env[turn_ids] = False
    self.is_world_env[turn_ids] = False
    self.is_forward_env[turn_ids] = False
    self.is_standing_env[turn_ids] = False
    self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]

  def get_gamepad_command(self) -> torch.Tensor:
    """Sticks centred on zero, scaled to each side of the range, with a dead
    zone (the base mapping centres the stick on the middle of the range)."""
    raw = (
      1.0 - self.gp.leftJoystickY.value,
      1.0 - self.gp.leftJoystickX.value,
      1.0 - self.gp.rightJoystickX.value,
    )
    ranges = (
      self.cfg.ranges.lin_vel_x,
      self.cfg.ranges.lin_vel_y,
      self.cfg.ranges.ang_vel_z,
    )
    command = torch.zeros(3, device=self.device)
    for i, (x, (lo, hi)) in enumerate(zip(raw, ranges, strict=True)):
      u = 2.0 * x - 1.0
      if abs(u) < 0.1:
        u = 0.0
      command[i] = u * hi if u > 0 else -u * lo
    return command


@dataclass(kw_only=True)
class TurnVelocityCommandCfg(UniformVelocityCommandCfg):
  rel_turn_envs: float = 0.15
  """Share of resamples that turn in place: no linear speed, a yaw rate of at
  least `turn_min_rate`. With independent uniform sampling a pure turn is ~2% of
  the commands, and policies forget how to start one from rest."""
  turn_min_rate: float = 0.2
  turn_max_rate: float | None = None

  def build(self, env: ManagerBasedRlEnv) -> TurnVelocityCommand:
    return TurnVelocityCommand(self, env)

  @classmethod
  def from_base(cls, base: UniformVelocityCommandCfg, **kw) -> TurnVelocityCommandCfg:
    return cls(**{f.name: getattr(base, f.name) for f in fields(base)}, **kw)
