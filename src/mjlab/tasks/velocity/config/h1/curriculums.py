"""Curriculum terms of the H1 velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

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
