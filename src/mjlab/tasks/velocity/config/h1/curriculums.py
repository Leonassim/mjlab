"""Curriculum terms of the H1 velocity task."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from mujoco_warp import SetConstGroup

from mjlab.managers.event_manager import recompute_groups

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class PushScaleStage(TypedDict):
  step: int
  scale: float


class push_scale:
  """Scale the push event's velocity range in stages (0 disables the pushes).

  The full range is the one in the event config at startup. Without a gait yet,
  a push is a fall, and the policy learns to stand rigidly instead of stepping.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    event_cfg = env.event_manager.get_term_cfg(cfg.params["event_name"])
    self.base = dict(event_cfg.params["velocity_range"])

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    stages: list[PushScaleStage],
  ) -> torch.Tensor:
    del env_ids
    scale = 0.0
    for stage in stages:
      if env.common_step_counter >= stage["step"]:
        scale = stage["scale"]
    event_cfg = env.event_manager.get_term_cfg(event_name)
    event_cfg.params["velocity_range"] = {
      k: (lo * scale, hi * scale) for k, (lo, hi) in self.base.items()
    }
    return torch.tensor([scale])


class reward_weight_after_resume:
  """Reward weight stages counted from the first call, not from step 0.

  mjlab restores the step counter on resume, so `mdp.reward_weight` stages at
  low step counts are already past when a trained policy is resumed: a new
  term would start at its final weight.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg, env
    self.start: int | None = None
    self.last = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict],
  ) -> torch.Tensor:
    del env_ids
    # The first call happens before the checkpoint restores the counter: a
    # jump of more than a few policy steps marks the resume.
    counter = env.common_step_counter
    if self.start is None or counter - self.last > 1000:
      self.start = counter
    self.last = counter
    term = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
      if counter - self.start >= stage["step"]:
        term.weight = stage["weight"]
    return torch.tensor([term.weight])


def _lerp(easy: Any, full: Any, s: float) -> Any:
  """Interpolate numbers nested in dicts, tuples and lists."""
  if isinstance(full, dict):
    return {k: _lerp(easy[k], v, s) for k, v in full.items()}
  if isinstance(full, (tuple, list)):
    return type(full)(_lerp(e, f, s) for e, f in zip(easy, full, strict=True))
  return easy + s * (full - easy)


class dr_scale:
  """Fade the robot-specific randomization in once a gait exists.

  Before `start` (in env steps) the listed startup events take their `easy`
  parameters and the actuator command latency `easy_lag` (in physics steps);
  from `end`, the values in the configs (the robot's); in between, `levels`
  equal steps, each redrawn for every env at once (redrawn at every reset, the
  masses tripled the iteration time). All of it from the start (links up to
  66 kg, 35 ms of latency, encoder errors up to 4 deg) kept the policy from
  finding a gait: it shuffled, feet 2 mm high, falling more after 2000
  iterations.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    # In the event manager's order: the torso CoM shift after the torso mass.
    self.order = [
      n for n in env.event_manager.active_terms["startup"] if n in cfg.params["easy"]
    ]
    self.full: dict[str, dict[str, Any]] = {}
    for name, easy in cfg.params["easy"].items():
      event_cfg = env.event_manager.get_term_cfg(name)
      assert event_cfg.mode == "startup", f"{name} must be a startup event"
      self.full[name] = {k: copy.deepcopy(event_cfg.params[k]) for k in easy}
    # Actuator groups share a buffer: one entry per buffer.
    buffers = {}
    for act in env.scene[cfg.params["entity_name"]]._actuators:
      if act._delay_buffer is not None:
        buffers[id(act._delay_buffer)] = act._delay_buffer
    self.buffers = list(buffers.values())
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
    s = min(max((env.common_step_counter - start) / (end - start), 0.0), 1.0)
    level = math.floor(s * levels) / levels
    if level != self.level:
      self.level = level
      recompute = SetConstGroup.NONE
      for name in self.order:
        event_cfg = env.event_manager.get_term_cfg(name)
        for key, value in easy[name].items():
          event_cfg.params[key] = _lerp(value, self.full[name][key], level)
        event_cfg.func(env, None, **event_cfg.params)
        if hasattr(event_cfg.func, "model_fields"):
          recompute |= recompute_groups(event_cfg.func.model_fields, env.sim.mj_model)
      if recompute:
        env.sim.recompute_constants(recompute)
      for buf, (lo, hi) in zip(self.buffers, self.full_lags, strict=True):
        buf.min_lag = round(easy_lag[0] + level * (lo - easy_lag[0]))
        buf.max_lag = round(easy_lag[1] + level * (hi - easy_lag[1]))
    return torch.tensor([level])
