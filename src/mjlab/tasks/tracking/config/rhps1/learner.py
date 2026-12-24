"""Learner side of the RHPS1 walking and stairs trainings; nothing here changes the robot, the task or the deployed policy's inputs.

RHPS1_CRITIC_STATE=1: the critic reads what decides the return. The tracking critic it replaces knew the bodies relative to the pelvis and a
motion reference held at zero in RL mode, but not the tilt of the robot, the load and state of its feet, nor the timers the rewards are paid on
(probe.py on pn4 3500: 66 % of the return's variance explained).
RHPS1_LEGS_ONLY=1: the policy acts on the twelve leg joints. The eighteen others (scale 0.007 rad per unit) barely move the robot, yet their noise
grew to std 2.0 with the entropy bonus and weighs in every log-probability. The network keeps its thirty outputs, the upper ones are zero.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from rsl_rl.modules.distribution import GaussianDistribution
from torch.distributions import Normal, kl_divergence

CRITIC_STATE = os.environ.get("RHPS1_CRITIC_STATE", "0") == "1"
LEGS_ONLY = os.environ.get("RHPS1_LEGS_ONLY", "0") == "1"
_DROPPED = ("command", "motion_anchor_pos_b", "motion_anchor_ori_b", "body_pos", "body_ori")
_LEG = ("CROTCH", "KNEE", "ANKLE")


def critic_state(env) -> torch.Tensor:
  """Tilt, height, feet (place, speed, load, tilt, time in the air) in the heading frame, reward timers, hidden joint deflections: 42 values."""
  from . import stairs as S

  rob, st = env.scene["robot"], env._stairs
  d = rob.data
  q = d.root_link_quat_w
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
  ground = env.scene["stairs_ground"].data.hit_pos_w[:, :3, 2]
  fp = d.body_link_pos_w[:, st.foot_ids] - d.root_link_pos_w[:, None]
  fv = d.body_link_lin_vel_w[:, st.foot_ids]
  turn = lambda v: torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)  # noqa: E731
  fp = turn(fp)
  fp[..., 2] = d.body_link_pos_w[:, st.foot_ids, 2] - 0.10 - ground[:, :2]
  pit, rol = S._foot_tilt(env)
  legs = getattr(env, "_leg_joint_ids", None)
  if legs is None:
    legs = env._leg_joint_ids = [i for i, n in enumerate(rob.joint_names) if any(k in n for k in _LEG)]
  defl = getattr(rob, "_rhps1_deflection", None)
  defl = torch.zeros(env.num_envs, len(legs), device=env.device) if defl is None else defl[:, legs]
  return torch.cat([
    d.projected_gravity_b, (d.root_link_pos_w[:, 2] - ground[:, 2])[:, None],
    fp.flatten(1), turn(fv).flatten(1), st.load / S.BW, pit, rol, st.air.clamp(max=2.0), st.up.clamp(max=2.0),
    torch.stack([st.since_land.clamp(max=3.0), st.t_go.clamp(max=5.0), st.t_stop.clamp(max=5.0), st.ocred], -1),
    10.0 * defl,
  ], -1).nan_to_num(0.0, 0.0, 0.0)


def critic_state_mirror(leg_names: list[str]) -> tuple[list[int], list[float]]:
  """Left-right mirror of critic_state, for the symmetry extension."""
  from mjlab.tasks.velocity.config.rhps1.rl_ext import _joint_perm_sign

  perm, sign = [0, 1, 2, 3], [1.0, -1.0, 1.0, 1.0]

  def add(p, s):
    o = len(perm)
    perm.extend(o + i for i in p)
    sign.extend(s)

  for _ in range(2):  # feet place, feet speed
    add([3, 4, 5, 0, 1, 2], [1.0, -1.0, 1.0] * 2)
  add([1, 0], [1.0, 1.0])  # load
  add([1, 0], [1.0, 1.0])  # sole pitch
  add([1, 0], [-1.0, -1.0])  # sole roll
  add([1, 0], [1.0, 1.0])  # air
  add([1, 0], [1.0, 1.0])  # up
  add([0, 1, 2, 3], [1.0] * 4)  # timers
  add(*_joint_perm_sign(leg_names))
  return perm, sign


def apply_critic(cfg) -> None:
  if not CRITIC_STATE:
    return
  from mjlab.managers.observation_manager import ObservationTermCfg

  t = cfg.observations["critic"].terms
  for k in _DROPPED:
    t.pop(k, None)
  t["critic_state"] = ObservationTermCfg(func=critic_state)
  # The same terms as the actor's, computed, stored and shuffled a second time for a distillation that does not run here: with 10 instants of
  # history that was 1345 of the 3163 numbers kept per sample.
  if cfg.observations.get("student") is not None and set(cfg.observations["student"].terms) == set(cfg.observations["actor"].terms):
    cfg.observations.pop("student")


class _Masked(nn.Module):
  def __init__(self, mask: torch.Tensor):
    super().__init__()
    self.register_buffer("mask", mask.clone())

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x * self.mask


class LegsGaussian(GaussianDistribution):
  """Gaussian on the outputs from ``first`` on (the twelve leg joints come last); the others are zero and carry no probability."""

  def __init__(self, output_dim: int, first: int = 18, **kwargs) -> None:
    super().__init__(output_dim, **kwargs)
    self.register_buffer("mask", (torch.arange(output_dim) >= first).float(), persistent=False)

  def update(self, mlp_output: torch.Tensor) -> None:
    super().update(mlp_output * self.mask)

  def sample(self) -> torch.Tensor:
    return super().sample() * self.mask

  def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return mlp_output * self.mask

  def as_deterministic_output_module(self) -> nn.Module:
    return _Masked(self.mask)

  @property
  def std(self) -> torch.Tensor:
    return self._distribution.stddev * self.mask + 1e-6 * (1.0 - self.mask)

  @property
  def entropy(self) -> torch.Tensor:
    return (self._distribution.entropy() * self.mask).sum(-1)

  def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    return (self._distribution.log_prob(outputs) * self.mask).sum(-1)

  def kl_divergence(self, old_params, new_params) -> torch.Tensor:
    k = kl_divergence(Normal(*old_params), Normal(*new_params))
    return (k * self.mask).nan_to_num(0.0).sum(-1)
