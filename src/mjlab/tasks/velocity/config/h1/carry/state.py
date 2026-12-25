"""Per-environment state of the carry task, shared by its events, rewards and actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class CarryState:
  """Box and grasp of each environment."""

  def __init__(self, num_envs: int, device: str):
    def zeros(size: int = 1) -> torch.Tensor:
      return torch.zeros(num_envs, size, device=device)

    def false() -> torch.Tensor:
      return torch.zeros(num_envs, dtype=torch.bool, device=device)

    self.size = zeros(3)  # depth, width, height
    self.offset = zeros(3)  # box centre from the middle of the hand plates
    self.face_stiffness, self.face_travel = zeros(), zeros()
    self.crush_force = zeros()
    self.contents_share, self.contents_travel = zeros(), zeros()

    # Grasp sequence, see arms.py.
    self.arm_reference = zeros(8)
    self.gap, self.final_gap = zeros(), zeros()  # between the hand plates
    self.contact_time, self.release_time = zeros(), zeros()
    self.touched, self.released, self.walking = false(), false(), false()
    self.placed = false()
    self.stand_pos, self.stand_quat = zeros(3), zeros(4)

    self.squeeze = zeros(2)  # force on each face, low-passed
    self.crushed = false()
    self.level, self.success = 0.0, 0.5


def carry_state(env: ManagerBasedRlEnv) -> CarryState:
  if not hasattr(env, "carry_state"):
    env.carry_state = CarryState(env.num_envs, env.device)  # ty: ignore[unresolved-attribute]
  return env.carry_state  # ty: ignore[unresolved-attribute]
