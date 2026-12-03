"""DC motor actuator with gear backlash, as in the goldenlungs `servo_model.py`.

The Feetech servos read their magnetic encoder on the output shaft, so their
position loop sees the gear play as a dead band on the error: no torque while
the output is within half the backlash of the target,

    e_db = sign(e) * max(|e| - backlash / 2, 0),
    tau = clip_dc(kp * e_db + kd * (vel_target - vel) + effort_target).

The back-EMF damping still acts inside the play (the CAD repo's model does the
same). The backlash is a per-env, per-joint tensor so it can be randomized
(see `randomize_backlash` in the GoldenLungs task).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import (
  DcMotorActuator,
  DcMotorActuatorCfg,
  dc_motor_clip,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity

BacklashDcMotorCfgT = TypeVar("BacklashDcMotorCfgT", bound="BacklashDcMotorActuatorCfg")


@dataclass(kw_only=True)
class BacklashDcMotorActuatorCfg(DcMotorActuatorCfg):
  """DC motor actuator with a dead band of `backlash` rad (full width)."""

  backlash: float = 0.0
  """Total gear play at the output [rad]; 0 disables it."""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> BacklashDcMotorActuator:
    return BacklashDcMotorActuator(self, entity, target_ids, target_names)


class BacklashDcMotorActuator(
  DcMotorActuator[BacklashDcMotorCfgT], Generic[BacklashDcMotorCfgT]
):
  """DcMotorActuator whose position error goes through the backlash dead band."""

  param_names = (*DcMotorActuator.param_names, "backlash")

  @staticmethod
  def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
    error = cmd.position_target - cmd.pos
    half = 0.5 * params["backlash"]
    error = torch.sign(error) * torch.clamp(torch.abs(error) - half, min=0.0)
    torque = params["stiffness"] * error
    torque = torque + params["damping"] * (cmd.velocity_target - cmd.vel)
    torque = torque + cmd.effort_target
    return dc_motor_clip(
      torque,
      params["saturation_effort"],
      params["velocity_limit_motor"],
      params["force_limit"],
      cmd.vel,
    )

  def __init__(
    self,
    cfg: BacklashDcMotorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self.backlash: torch.Tensor | None = None
    self.default_backlash: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self.backlash = torch.full(
      (data.nworld, len(self._target_names)),
      self.cfg.backlash,
      dtype=torch.float,
      device=device,
    )
    self.default_backlash = self.backlash.clone()

  def set_backlash(self, env_ids: torch.Tensor, backlash: torch.Tensor) -> None:
    """Set the backlash [rad] of `env_ids`, in place (the fused group holds a
    view of this tensor)."""
    assert self.backlash is not None
    self.backlash[env_ids] = backlash
