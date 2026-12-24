"""Mirror loss for the RHPS1 tracking task (rsl-rl Symmetry extension).

Every tracking checkpoint limps: one swing lasts 10-40 % longer than the other,
and which side flips between checkpoints (J: 0.62/0.85 s at 5000, 0.74/0.64 at
15000, 0.84/0.57 at 17500) while the BWC is symmetric (0.61/0.61). The mirror
loss asks the actor to map mirrored observations to mirrored actions, as the
velocity task already does.

Only groups whose every term has a rule are mirrored. The tracking critic
carries privileged terms (the motion `command`, anchor pose, body positions)
that the velocity rules would mirror wrongly; it is left unchanged, which is
enough for the mirror loss (it only evaluates the actor). Keep
use_data_augmentation False.
"""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.tasks.velocity.config.rhps1.rl_ext import (
  _VEC3_ANG_SIGN,
  _VEC3_CMD_SIGN,
  _VEC3_LIN_SIGN,
  _joint_perm_sign,
  _tile_block,
)

_RULES = {
  "base_lin_vel": ([0, 1, 2], list(_VEC3_LIN_SIGN)),
  "projected_gravity": ([0, 1, 2], list(_VEC3_LIN_SIGN)),
  "base_ang_vel": ([0, 1, 2], list(_VEC3_ANG_SIGN)),
  "velocity_command": ([0, 1, 2], list(_VEC3_CMD_SIGN)),
  # Without a rule the whole actor group went unmirrored while the actions were
  # mirrored: ff1 (2026-10-31) fell from slot 20's reward 70 to 40.
  "foot_force": ([1, 0], [1.0, 1.0]),
  # L <-> R, sagittal mirror: fy, mx, mz change sign.
  "foot_wrench": ([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], [1.0, -1.0, 1.0, -1.0, 1.0, -1.0] * 2),
}
# RHPS1_STAIRS: the height map flips left-right; the task flags do not change.
from .learner import critic_state_mirror  # noqa: E402
from . import stairs as _stairs  # noqa: E402
from .stairs import scan_mirror_perm as _scan_perm  # noqa: E402

_RULES["height_scan"] = (_scan_perm(), [1.0] * len(_scan_perm()))
_RULES["stairs_state"] = ([0, 1, 2], [1.0, 1.0, 1.0])
_RULES["stairs_cmd"] = ([0, 1, 2, 3, 4, 5, 6], [1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0])  # command, tracked velocity, stall timer
_RULES["critic_state"] = None  # needs the joint names: filled in _build
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")

_specs: dict[int, dict] = {}


def _build(env) -> dict:
  u = env.unwrapped
  device = u.device
  jperm, jsign = _joint_perm_sign(list(u.scene["robot"].joint_names))
  _RULES["critic_state"] = critic_state_mirror([n for n in u.scene["robot"].joint_names if any(k in n for k in ("CROTCH", "KNEE", "ANKLE"))])
  out: dict = {"groups": {}}
  om = u.observation_manager
  for group, names in om.active_terms.items():
    if not all(n in _RULES or n in _JOINT_TERMS for n in names):
      continue
    perm: list[int] = []
    sign: list[float] = []
    offset = 0
    for name, dims in zip(names, om.group_obs_term_dim[group]):
      total = int(np.prod(dims))
      bp, bs = (jperm, jsign) if name in _JOINT_TERMS else _RULES[name]
      p, s = _tile_block(bp, bs, total, offset)
      perm += p
      sign += s
      offset += total
    out["groups"][group] = (
      torch.tensor(perm, dtype=torch.long, device=device),
      torch.tensor(sign, device=device),
    )
  am = u.action_manager
  perm, sign, offset = [], [], 0
  for term_name in am.active_terms:
    term = am.get_term(term_name)
    bp, bs = _joint_perm_sign(list(term.target_names))
    p, s = _tile_block(bp, bs, term.action_dim, offset)
    perm += p
    sign += s
    offset += term.action_dim
  out["actions"] = (
    torch.tensor(perm, dtype=torch.long, device=device),
    torch.tensor(sign, device=device),
  )
  return out


def rhps1_tracking_mirror(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
  """Returns [original; mirrored] along the batch dimension, as rsl-rl expects."""
  if id(env) not in _specs:
    _specs[id(env)] = _build(env)
  sp = _specs[id(env)]
  obs_out = None
  if obs is not None:
    mirrored = {}
    for key in obs.keys():
      if key in sp["groups"]:
        perm, sign = sp["groups"][key]
        mirrored[key] = obs[key][..., perm] * sign
      else:
        mirrored[key] = obs[key]
    obs_out = torch.cat([obs, TensorDict(mirrored, batch_size=obs.batch_size)], dim=0)
  actions_out = None
  if actions is not None:
    perm, sign = sp["actions"]
    actions_out = torch.cat([actions, actions[..., perm] * sign], dim=0)
  return obs_out, actions_out


# ---------------------------------------------------------------------------
# Lipschitz gradient penalty (RHPS1_LIPSCHITZ_W), after Chen et al., "Learning
# Smooth Humanoid Locomotion through Lipschitz-Constrained Policies".
#
# The real robot holds a 5.5 Hz limit cycle at rest after walking (2026-10-15):
# the drives follow their commands normally, the body twists ~0.5 deg in yaw
# (8x what the hip yaw encoders see, a compliance the sim does not have) and the
# policy, reacting to the gyro and the estimated velocity, keeps it going.
# Bounding how much the actions move per unit of observation lowers that loop
# gain whatever the unmodelled mode is.
#
# The gradient is taken w.r.t. the NORMALISED actor input, so one input std
# weighs the same in every unit, and only on the inputs that close the loop
# (RHPS1_LIPSCHITZ_OBS, actor-obs index ranges; default: base lin vel history,
# base ang vel, joint pos, joint vel -- not gravity, command or last action).
# ||J||_F^2 is estimated with one random projection per sample (Hutchinson).
# ---------------------------------------------------------------------------

import os as _os

from rsl_rl.algorithms import PPO as _PPO


class _MirrorAndLipschitz:
  """Stands in for rsl-rl's Symmetry object: mirror loss (if any) + gradient penalty."""

  use_data_augmentation = False
  use_mirror_loss = True
  mirror_loss_coeff = 1.0

  def __init__(self, inner, coeff: float, ranges: list[tuple[int, int]], samples: int):
    self.inner = inner
    self.coeff = coeff
    self.ranges = ranges
    self.samples = samples
    self.use_data_augmentation = bool(inner and inner.use_data_augmentation)
    self.gp_sum = 0.0
    self.gp_n = 0

  def augment_batch(self, batch, original_batch_size):
    if self.inner:
      self.inner.augment_batch(batch, original_batch_size)

  def compute_loss(self, actor, batch, original_batch_size):
    loss = torch.zeros((), device=batch.actions.device)
    if self.inner:
      m = self.inner.compute_loss(actor, batch, original_batch_size)
      if self.inner.use_mirror_loss:
        loss = loss + self.inner.mirror_loss_coeff * m
    n = min(original_batch_size, self.samples)
    obs = batch.observations[:n]
    group = actor.obs_groups[0]
    assert len(actor.obs_groups) == 1, "gradient penalty expects a single actor obs group"
    x = obs[group].detach().clone().requires_grad_(True)
    td = obs.clone()
    td[group] = x
    mu = actor(td)
    v = torch.randn_like(mu)
    (g,) = torch.autograd.grad((mu * v).sum(), x, create_graph=True)
    norm = actor.obs_normalizer
    if hasattr(norm, "_std"):
      g = g * (norm._std + norm.eps)
    mask = torch.zeros(g.shape[-1], dtype=torch.bool, device=g.device)
    for a, b in self.ranges:
      mask[a:b] = True
    gp = (g[:, mask] ** 2).sum(-1).mean()
    self.gp_sum += float(gp.detach())
    self.gp_n += 1
    return loss + self.coeff * gp


class _BoundLoss:
  """Penalty on the action mean beyond +-bound, chained after the mirror / Lipschitz losses.

  Past the env's action clip every sample gives the same clipped action, so PPO has no
  gradient there: rl40-43 armed on flat ground with means near 130 (clip 12) and fell
  without learning. Hold steps, whose actions are ignored, let the mean drift there.
  """

  use_mirror_loss = True
  mirror_loss_coeff = 1.0

  def __init__(self, inner, coeff: float, bound: float):
    self.inner = inner
    self.coeff = coeff
    self.bound = bound
    self.use_data_augmentation = bool(inner and inner.use_data_augmentation)
    self.sum = self.frac = 0.0
    self.n = 0

  def augment_batch(self, batch, original_batch_size):
    if self.inner:
      self.inner.augment_batch(batch, original_batch_size)

  def compute_loss(self, actor, batch, original_batch_size):
    # Read the update's own forward pass before the inner losses run the actor again.
    mu = actor.output_distribution_params[0][:original_batch_size]
    ex = torch.relu(mu.abs() - self.bound)
    b = ex.pow(2).sum(-1).mean()
    self.sum += float(b.detach())
    self.frac += float((ex > 0).any(-1).float().mean())
    self.n += 1
    loss = self.coeff * b
    if self.inner:
      m = self.inner.compute_loss(actor, batch, original_batch_size)
      if self.inner.use_mirror_loss:
        loss = loss + self.inner.mirror_loss_coeff * m
    return loss


class _JerkLoss:
  """RHPS1_JERK_W (> 0): squared jerk of the policy mean's leg targets over 4 consecutive rollout steps, (rad/s^3)^2.

  A loss on the mean, not a reward: the third difference of the sampled actions is mostly exploration noise (x20
  variance at Nyquist), which buried the signal. On the slot 29 bench 99.9 % of the leg-target jerk is above 3 Hz.
  """

  use_mirror_loss = True
  mirror_loss_coeff = 1.0

  def __init__(self, inner, coeff: float, ppo, env, samples: int):
    self.inner, self.coeff, self.ppo, self.samples = inner, coeff, ppo, samples
    self.win = int(_os.environ.get("RHPS1_JERK_WIN", "1"))
    self.use_data_augmentation = bool(inner and inner.use_data_augmentation)
    u = env.unwrapped
    self.dt = u.step_dt
    am = u.action_manager
    cols, scale, offset = [], [], 0
    for name in am.active_terms:
      term = am.get_term(name)
      sc = torch.as_tensor(term._scale, device=u.device, dtype=torch.float32)
      sc = sc[0] if sc.ndim == 2 else sc.expand(term.action_dim)
      for i, n in enumerate(term.target_names):
        if any(k in n for k in ("CROTCH", "KNEE", "ANKLE")):
          cols.append(offset + i)
          scale.append(sc[i])
      offset += term.action_dim
    self.cols = torch.tensor(cols, device=u.device)
    self.scale = torch.stack(scale)
    self.sum = 0.0
    self.n = 0

  def augment_batch(self, batch, original_batch_size):
    if self.inner:
      self.inner.augment_batch(batch, original_batch_size)

  def compute_loss(self, actor, batch, original_batch_size):
    loss = torch.zeros((), device=batch.actions.device)
    if self.inner:
      m = self.inner.compute_loss(actor, batch, original_batch_size)
      if self.inner.use_mirror_loss:
        loss = loss + self.inner.mirror_loss_coeff * m
    st = self.ppo.storage
    T, N = st.dones.shape[:2]
    dev = st.dones.device
    W = self.win
    K = W + 3
    t = torch.randint(0, T - K + 1, (self.samples,), device=dev)
    e = torch.randint(0, N, (self.samples,), device=dev)
    d = st.dones[..., 0] > 0
    ok = ~torch.stack([d[t + k, e] for k in range(K - 1)]).any(0)
    obs = st.observations
    td = torch.cat([obs[t + k, e] for k in range(K)], 0)
    mu = (actor(td)[:, self.cols] * self.scale).view(K, self.samples, -1)
    mu = mu.unfold(0, W, 1).mean(-1)  # moving average over W steps: drops the step-to-step reaction to noise
    m0, m1, m2, m3 = mu
    j = (m3 - 3 * m2 + 3 * m1 - m0) / self.dt**3
    jj = ((j**2).sum(-1) * ok).sum() / ok.sum().clamp(min=1)
    self.sum += float(jj.detach())
    self.n += 1
    return loss + self.coeff * jj


class _TargetVibration:
  """RHPS1_TGT_VIB_W (> 0): reward cost on the leg targets' speed in RHPS1_TGT_VIB_HZ (default 4,12), the tremor itself.

  action_rate charges the wkvlw20 tremor 0.004/s at 200 Hz (2026-12-13): each 5 ms step is tiny. The same band on the
  sampled actions would mostly charge the exploration noise and collapse the std, so the noise's own energy is taken
  out: y(a)^2 - y(a - mu)^2 = y(mu)^2 + 2 y(mu) y(noise), whose expectation and gradient are those of the mean.
  """

  def __init__(self, env, weight: float, lo: float, hi: float, ramp: int):
    from scipy.signal import butter

    u = env.unwrapped
    self.env, self.weight, self.dt, self.ramp = u, weight, u.step_dt, ramp
    am = u.action_manager
    cols, scale, offset = [], [], 0
    for name in am.active_terms:
      term = am.get_term(name)
      sc = torch.as_tensor(term._scale, device=u.device, dtype=torch.float32)
      sc = sc[0] if sc.ndim == 2 else sc.expand(term.action_dim)
      for i, n in enumerate(term.target_names):
        if any(k in n for k in ("CROTCH", "KNEE", "ANKLE")):
          cols.append(offset + i)
          scale.append(sc[i])
      offset += term.action_dim
    self.cols = torch.tensor(cols, device=u.device)
    self.scale = torch.stack(scale)
    self.sos = butter(2, (lo, hi), "bandpass", fs=1.0 / self.dt, output="sos").tolist()
    n = u.num_envs
    self.prev = torch.zeros(2, n, len(cols), device=u.device)  # sampled, noise
    self.z = torch.zeros(len(self.sos), 2, 2, n, len(cols), device=u.device)
    self.fresh = torch.ones(n, dtype=torch.bool, device=u.device)
    self.steps = self.n = 0
    self.mean_sq = self.cost_sum = self.med = 0.0

  def filt(self, a: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Band-passed target speed (rad/s) of the sampled actions and of their noise, (2, envs, joints)."""
    x = torch.stack((a, a - mu))[..., self.cols] * self.scale
    f = self.fresh[None, :, None]
    y = torch.where(f, torch.zeros_like(x), (x - self.prev) / self.dt)
    self.prev = x
    self.z = torch.where(f, torch.zeros_like(self.z), self.z)
    for k, (b0, b1, b2, _, a1, a2) in enumerate(self.sos):
      out = b0 * y + self.z[k, 0]
      self.z[k, 0] = b1 * y - a1 * out + self.z[k, 1]
      self.z[k, 1] = b2 * y - a2 * out
      y = out
    return y

  def cost(self, a: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    hold = getattr(self.env, "_action_hold_steps", None)
    if hold is not None:
      self.fresh = self.fresh | (self.env.episode_length_buf <= hold)  # held: the outputs are ignored
    y = self.filt(a, mu)
    self.fresh = torch.zeros_like(self.fresh)
    self.steps += 1
    k = self.steps - 24 * int(_os.environ.get("RHPS1_TGT_VIB_START", "0"))  # it -> env steps (24 per it)
    r = min(1.0, max(0.0, k / self.ramp)) if self.ramp > 0 else float(k >= 0)
    if _stairs.AUTO:
      r = _stairs.auto_share(self.env, "target_vibration")
    c = r * self.weight * self.dt * (y[0] ** 2 - y[1] ** 2).sum(-1)
    e = ((y[0] - y[1]) ** 2).mean(-1)
    self.mean_sq += float(e.mean())
    self.med += float(e.median())  # the typical env: pushes, falls and resets dominate the mean
    self.cost_sum += float(c.mean()) / self.dt
    self.n += 1
    return c


PAID_ONCE = tuple("stairs_" + n for n in (
  "fall_cost", "touchdown", "impact", "retr", "cadence", "step", "inpl", "tread", "arrival", "progress", "oprog", "riser_kick"))


class RHPS1PPO(_PPO):
  """PPO with the optional Lipschitz gradient penalty and action-mean bound above."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    coeff = float(_os.environ.get("RHPS1_LIPSCHITZ_W", "0"))
    if coeff > 0:
      spec = _os.environ.get("RHPS1_LIPSCHITZ_OBS", "0:18,21:81")
      ranges = [tuple(int(v) for v in r.split(":")) for r in spec.split(",")]
      samples = int(_os.environ.get("RHPS1_LIPSCHITZ_SAMPLES", "4096"))
      self.symmetry = _MirrorAndLipschitz(self.symmetry, coeff, ranges, samples)
    bw = float(_os.environ.get("RHPS1_BOUND_W", "0"))
    if bw > 0:
      self.symmetry = _BoundLoss(self.symmetry, bw, float(_os.environ.get("RHPS1_BOUND", "8")))
    jw = float(_os.environ.get("RHPS1_JERK_W", "0"))
    if jw > 0:
      inner = self.symmetry
      while not hasattr(inner, "env"):
        inner = inner.inner
      self.symmetry = _JerkLoss(self.symmetry, jw, self, inner.env, int(_os.environ.get("RHPS1_JERK_SAMPLES", "4096")))
    self._tvib = None
    vw = float(_os.environ.get("RHPS1_TGT_VIB_W", "0"))
    if vw > 0:
      lo, hi = (float(v) for v in _os.environ.get("RHPS1_TGT_VIB_HZ", "4,12").split(","))
      inner = self.symmetry
      while not hasattr(inner, "env"):
        inner = inner.inner  # the env comes with the mirror loss (RHPS1_MIRROR=1)
      self._tvib = _TargetVibration(inner.env, vw, lo, hi, int(_os.environ.get("RHPS1_TGT_VIB_RAMP", "0")))
    kc = float(_os.environ.get("RHPS1_KL_CLIP", "0"))
    if kc > 0:
      # Adaptive LR on the executed actions: moves of a mean past the env's clip change nothing, yet they kept
      # the KL above target and the LR at its 1e-5 floor from rl40 on.
      kl = self.actor.get_kl_divergence

      def _clipped_kl(old, new):
        return kl((old[0].clamp(-kc, kc), *old[1:]), (new[0].clamp(-kc, kc), *new[1:]))

      self.actor.get_kl_divergence = _clipped_kl
    self._floor, self._floor_env = float(_os.environ.get("RHPS1_REWARD_FLOOR", "0")), None
    self._floor_hits, self._floor_n = 0.0, 0
    self._kl_log = _os.environ.get("RHPS1_KL_LOG", "0") == "1"
    if self._kl_log:
      # Diagnostics for the adaptive-LR floor: the KL seen by each minibatch (the first one comes before any
      # gradient step of this update), and its mean-shift part alone.
      self._kl_vals, self._kl_mu = [], []
      kl_fn = self.actor.get_kl_divergence

      def _logged_kl(old, new):
        k = kl_fn(old, new)
        self._kl_vals.append(float(k.mean()))
        self._kl_mu.append(float((((old[0] - new[0]) ** 2) / (2 * new[1] ** 2)).sum(-1).mean()))
        return k

      self.actor.get_kl_divergence = _logged_kl

  def process_env_step(self, obs, rewards, dones, extras):
    if self._tvib is not None:
      rewards = rewards - self._tvib.cost(self.transition.actions, self.transition.distribution_params[0])
      self._tvib.fresh = self._tvib.fresh | (dones > 0)
    if self._floor < 0:
      rewards = self._floored(rewards)
    return super().process_env_step(obs, rewards, dones, extras)

  def _floored(self, rewards):
    """RHPS1_REWARD_FLOOR=-50 (per second): lowest running reward of a step. The squared posture costs have no bound: while a robot falls, the sole cost
    alone reaches -2000/s and made 59 % of the return's variance on slot 32's final rewards (probe.py), so after the advantages are normalised everything
    the robot does on its feet weighed almost nothing. What is paid once (a fall, a landing, a step) is kept apart: it falls in a single 20 ms step, where
    the floor would erase it. pr1's first run had that fault: landings cost 1 instead of up to 15, and stayed at 0.30 m/s."""
    e = self._floor_env
    if e is None:
      inner = self.symmetry
      while not hasattr(inner, "env"):
        inner = inner.inner
      e = self._floor_env = inner.env.unwrapped
      names = e.reward_manager.active_terms
      self._floor_i = [i for i, n in enumerate(names) if n in PAID_ONCE]
    once = e.reward_manager._step_reward[:, self._floor_i].sum(-1) * e.step_dt
    run = rewards - once
    self._floor_hits += float((run < self._floor * e.step_dt).float().mean())
    self._floor_n += 1
    return run.clamp(min=self._floor * e.step_dt) + once

  def _auto_exploration(self):
    """RHPS1_AUTO_STD="1.0,0.6:0.1:0.4": cap on the exploration noise, from 1.0 at progress 0.1 to 0.6 at 0.4 (the smoothness terms bill the noise
    otherwise); the entropy bonus fades to zero over the same stretch."""
    spec = _os.environ.get("RHPS1_AUTO_STD", "")
    if not (_stairs.AUTO and spec):
      return
    inner = self.symmetry
    while not hasattr(inner, "env"):
      inner = inner.inner
    caps, a, b = spec.split(":")
    hi, lo = (float(x) for x in caps.split(","))
    r = min(1.0, max(0.0, (_stairs.auto_progress(inner.env.unwrapped) - float(a)) / (float(b) - float(a))))
    if not hasattr(self, "_ent0"):
      self._ent0 = self.entropy_coef
    self.entropy_coef = self._ent0 * (1.0 - r)
    with torch.no_grad():
      self.actor.distribution.std_param.clamp_(max=hi + (lo - hi) * r)

  def _policy_move(self) -> float:
    """How far this iteration moved the policy: KL from the one that collected the rollout, on 8192 of its samples. 0.01 to 0.02 is the usual pace."""
    st = self.storage
    T, N = st.rewards.shape[:2]
    t = torch.randint(0, T, (8192,), device=st.rewards.device)
    e = torch.randint(0, N, (8192,), device=st.rewards.device)
    with torch.no_grad():
      self.actor(st.observations[t, e], stochastic_output=True)
      new = self.actor.output_distribution_params
      return float(self.actor.get_kl_divergence(tuple(p[t, e] for p in st.distribution_params), new).mean())

  def _adapt_lr(self, kl: float) -> None:
    """RHPS1_LR_KL="target,lowest,highest" with --agent.algorithm.schedule fixed: the learning rate is moved once per iteration, by 1.2, to keep
    the move near the target. rsl-rl's own schedule reacts to every mini-batch and has pinned four trainings at its 1e-5 floor."""
    spec = _os.environ.get("RHPS1_LR_KL", "")
    if not spec:
      return
    target, lo, hi = (float(x) for x in spec.split(","))
    lr = self.learning_rate / 1.2 if kl > 1.3 * target else self.learning_rate * 1.2 if kl < target / 1.3 else self.learning_rate
    self.learning_rate = min(hi, max(lo, lr))
    for g in self.optimizer.param_groups:
      g["lr"] = self.learning_rate

  def update(self):
    loss = super().update()
    loss["policy_move_kl"] = self._policy_move()
    if self._floor_n:
      loss["steps_on_reward_floor"] = self._floor_hits / self._floor_n
      self._floor_hits, self._floor_n = 0.0, 0
    self._adapt_lr(loss["policy_move_kl"])
    self._auto_exploration()
    if self._tvib is not None and self._tvib.n:
      loss["target_vib_deg_s"] = (self._tvib.mean_sq / self._tvib.n) ** 0.5 * 57.2958
      loss["target_vib_median_deg_s"] = (self._tvib.med / self._tvib.n) ** 0.5 * 57.2958
      loss["target_vib_cost_per_s"] = self._tvib.cost_sum / self._tvib.n
      self._tvib.mean_sq = self._tvib.cost_sum = self._tvib.med = 0.0
      self._tvib.n = 0
    if isinstance(self.symmetry, _JerkLoss) and self.symmetry.n:
      loss["leg_target_jerk"] = self.symmetry.sum / self.symmetry.n
      self.symmetry.sum, self.symmetry.n = 0.0, 0
    sym = self.symmetry.inner if isinstance(self.symmetry, _JerkLoss) else self.symmetry
    if isinstance(sym, _BoundLoss) and sym.n:
      loss["action_bound"] = sym.sum / sym.n
      loss["action_bound_frac"] = sym.frac / sym.n
      sym.sum = sym.frac = 0.0
      sym.n = 0
    sym = sym.inner if isinstance(sym, _BoundLoss) else sym
    if isinstance(sym, _MirrorAndLipschitz) and sym.gp_n:
      loss["lipschitz_gp"] = sym.gp_sum / sym.gp_n
      sym.gp_sum, sym.gp_n = 0.0, 0
    if self._kl_log and self._kl_vals:
      loss["kl_first"], loss["kl_mean"] = self._kl_vals[0], sum(self._kl_vals) / len(self._kl_vals)
      loss["kl_mu_first"], loss["kl_mu_mean"] = self._kl_mu[0], sum(self._kl_mu) / len(self._kl_mu)
      self._kl_vals, self._kl_mu = [], []
    return loss
