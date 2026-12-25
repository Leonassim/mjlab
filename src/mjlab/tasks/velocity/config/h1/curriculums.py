"""Curriculum terms of the H1 tasks."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from mujoco_warp import SetConstGroup

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import recompute_groups

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class ScaleStage(TypedDict):
  step: int
  scale: float


class push_scale:
  """Scale the push velocities in stages. Before a gait exists a push is a fall, and
  teaches a rigid stance."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self.push = env.event_manager.get_term_cfg(cfg.params["event_name"])
    self.full = dict(self.push.params["velocity_range"])

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    stages: list[ScaleStage],
  ) -> torch.Tensor:
    del env_ids, event_name
    reached = [s["scale"] for s in stages if env.common_step_counter >= s["step"]]
    scale = reached[-1] if reached else 0.0
    self.push.params["velocity_range"] = {
      axis: (low * scale, high * scale) for axis, (low, high) in self.full.items()
    }
    return torch.tensor([scale])


class bump_scale:
  """Ramp the forces of bump events from `scale0` to 1 over `steps`, counted from the
  first call."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self.events = [env.event_manager.get_term_cfg(n) for n in cfg.params["event_names"]]
    self.full = [event.params["force_range"] for event in self.events]
    self.start: int | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_names: tuple[str, ...],
    scale0: float,
    steps: int,
  ) -> torch.Tensor:
    del env_ids, event_names
    if self.start is None:
      self.start = env.common_step_counter
    progress = min(1.0, (env.common_step_counter - self.start) / steps)
    scale = scale0 + (1.0 - scale0) * progress
    for event, (low, high) in zip(self.events, self.full, strict=True):
      event.params["force_range"] = (low * scale, high * scale)
    return torch.tensor(scale)


def _lerp(easy: Any, full: Any, s: float) -> Any:
  """Interpolate numbers nested in dicts, tuples and lists."""
  if isinstance(full, dict):
    return {k: _lerp(easy[k], v, s) for k, v in full.items()}
  if isinstance(full, (tuple, list)):
    return type(full)(_lerp(e, f, s) for e, f in zip(easy, full, strict=True))
  return easy + s * (full - easy)


class dr_scale:
  """Fade in the randomization fitted on the robot, once a gait exists.

  Before step `start` the startup events of `easy` take its parameters, and the actuators
  its latency. From step `end` they take the ones of the configuration. In between the
  models are redrawn at each of the `levels`: at every reset it would triple the
  iteration time.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    easy = cfg.params["easy"]
    # In the order of the event manager: the CoM shift comes after the masses.
    self.events = {
      name: env.event_manager.get_term_cfg(name)
      for name in env.event_manager.active_terms["startup"]
      if name in easy
    }
    assert self.events.keys() == easy.keys(), "startup events only"
    self.full = {
      name: {key: copy.deepcopy(event.params[key]) for key in easy[name]}
      for name, event in self.events.items()
    }
    # The actuator groups share buffers.
    actuators = env.scene[cfg.params["entity_name"]].actuators
    buffers = {id(a._delay_buffer): a._delay_buffer for a in actuators}
    self.buffers = [buffer for buffer in buffers.values() if buffer is not None]
    self.full_lags = [(b.min_lag, b.max_lag) for b in self.buffers]
    self.level: float | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    entity_name: str,
    easy: dict[str, dict[str, Any]],
    easy_lag: tuple[int, int],
    start: int,
    end: int,
    levels: int,
  ) -> torch.Tensor:
    del env_ids, entity_name
    progress = (env.common_step_counter - start) / (end - start)
    level = math.floor(min(max(progress, 0.0), 1.0) * levels) / levels
    if level != self.level:
      self.level = level
      self._redraw(env, easy, level)
      for buffer, lags in zip(self.buffers, self.full_lags, strict=True):
        buffer.min_lag, buffer.max_lag = (
          round(_lerp(e, f, level)) for e, f in zip(easy_lag, lags, strict=True)
        )
    return torch.tensor([level])

  def _redraw(
    self, env: ManagerBasedRlEnv, easy: dict[str, dict[str, Any]], level: float
  ) -> None:
    recompute = SetConstGroup.NONE
    for name, event in self.events.items():
      event.params.update(_lerp(easy[name], self.full[name], level))
      event.func(env, None, **event.params)
      if hasattr(event.func, "model_fields"):
        recompute |= recompute_groups(event.func.model_fields, env.sim.mj_model)
    if recompute:
      env.sim.recompute_constants(recompute)
