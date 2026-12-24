"""Fuse FiniteDifferencePdActuator instances of one structure into a single actuator.

The RHPS1 articulation builds 15 of them (one per joint group). Each runs ~100 small
kernels per physics substep, 8 substeps per policy step: the launches, not the GPU,
set the training speed (tardis 2026-11-30: 2/3 of env.step at 256 and 3584 envs).
Actuators sharing every structural switch (posture filter, low-level lag, series
spring, cylinder drive, damper, delay settings) are merged: per-target state and
parameter tensors are concatenated, scalar parameters become per-target tensors.

The action delay stays drawn per env AND per original group, as before: one
DelayBuffer over num_envs x groups batch entries, each group padded to the largest.

Enabled by RHPS1_FUSE_ACT=1 (mjlab.entity.entity).
"""

from __future__ import annotations

import contextlib
import copy
import os

import torch

from mjlab.actuator.finite_difference_pd_actuator import FiniteDifferencePdActuator
from mjlab.utils.buffers import DelayBuffer

# Per-target tensors (last dim = targets), concatenated across the fused group.
_STATE = (
  "stiffness", "damping", "force_limit", "default_stiffness", "default_damping",
  "default_force_limit", "_last_position_target", "_filtered_position_target",
  "_posture_q", "_posture_qd", "posture_stiffness", "default_posture_stiffness",
  "_lag_q", "_lag_qd", "_lag_scale", "_series_k", "_series_c", "_desired_velocity_target",
  "_elapsed_since_target_update", "_initialized", "_q_lower", "_q_upper", "_v_max",
  "_executed_position_target", "_raw_torque_peak", "_raw_torque_peak_kp",
  "_raw_torque_peak_kd",
)
# Scalar cfg parameters read through the _p_* slots of the hot path.
_SCALARS = ("_p_vtl", "_p_vf_alpha", "_p_lag_hz", "_p_vff_lead", "_p_vd_di", "_p_vd_ds")
_RANGES = ("_p_lag_rng", "_p_sk_rng", "_p_sc_rng", "_p_dg_rng")


def enabled() -> bool:
  return os.environ.get("RHPS1_FUSE_ACT", "0") == "1"


def compile_enabled() -> bool:
  return os.environ.get("RHPS1_COMPILE_ACT", "0") == "1"


def compile_computes(custom: list) -> None:
  """torch.compile each stateful PD actuator's compute (RHPS1_COMPILE_ACT=1): fuses its ~100 elementwise
  kernels; 262 -> 192 ms per env step at 256 envs on top of the fusion (tardis 2026-11-30)."""
  for a in custom:
    if isinstance(a, FiniteDifferencePdActuator):
      a.compute = torch.compile(a.compute, dynamic=False)


def structure_key(a: FiniteDifferencePdActuator) -> tuple:
  c = a.cfg
  return (
    type(a), c.transmission_type, c.posture_task_stiffness is not None, c.posture_velocity_target,
    c.posture_task_damping_ratio, c.posture_task_accel_max, c.velocity_ff_lead > 0.0,
    c.lowlevel_lag_hz > 0.0, c.series_stiffness_range is not None, c.drive_cylinders,
    c.drive_damping, c.drive_kp_pos, c.drive_ki_hz, c.drive_rotor_inertia, c.velocity_damper_di > 0.0,
    c.velocity_limits is None, c.velocity_target_limit is None, c.velocity_target_filter_alpha > 0.0,
    c.position_target_filter_alpha, c.target_change_epsilon, c.torque_feasibility_ratio,
    c.delay_min_lag, c.delay_max_lag, c.delay_update_period, c.delay_hold_prob,
    c.delay_per_env_phase, a.velocity_damper_progress, a.torque_feasibility_progress,
    a._drive_qm is not None,
  )


class GroupedDelay:
  """One DelayBuffer standing for one per original actuator: batch = env x group.

  Duck-types the DelayBuffer calls of actuator.delay_command on (num_envs, targets, 3)
  stacked commands, and set_lags / reset on env ids.
  """

  def __init__(self, template: DelayBuffer, sizes: list[int], num_envs: int, device: str):
    self.n, self.g, self.s = num_envs, len(sizes), max(sizes)
    self.nt = sum(sizes)
    self.buf = DelayBuffer(
      min_lag=template.min_lag, max_lag=template.max_lag, batch_size=num_envs * self.g,
      device=device, per_env=template.per_env, hold_prob=template.hold_prob,
      update_period=template.update_period, per_env_phase=template.per_env_phase,
    )
    idx, inv, o = [], [], 0
    for gi, sz in enumerate(sizes):
      idx.append(list(range(o, o + sz)) + [self.nt] * (self.s - sz))  # pad -> zero column
      inv += [gi * self.s + k for k in range(sz)]
      o += sz
    self.idx = torch.tensor(idx, device=device, dtype=torch.long)  # (G, S)
    self.inv = torch.tensor(inv, device=device, dtype=torch.long)  # (targets,)
    self.ar = torch.arange(self.g, device=device)

  def _rows(self, env_ids) -> torch.Tensor:
    if isinstance(env_ids, slice) or env_ids is None:
      env_ids = torch.arange(self.n, device=self.idx.device)[env_ids if env_ids is not None else slice(None)]
    env_ids = torch.as_tensor(env_ids, device=self.idx.device, dtype=torch.long)
    return (env_ids[:, None] * self.g + self.ar[None]).reshape(-1)

  def _group(self, x: torch.Tensor) -> torch.Tensor:
    pad = torch.cat((x, torch.zeros_like(x[:, :1])), dim=1)
    return pad[:, self.idx].reshape(self.n * self.g, self.s, *x.shape[2:])

  def _ungroup(self, y: torch.Tensor) -> torch.Tensor:
    return y.reshape(self.n, self.g * self.s, *y.shape[2:])[:, self.inv]

  @property
  def is_initialized(self) -> bool:
    return self.buf.is_initialized

  def append(self, x: torch.Tensor) -> None:
    self.buf.append(self._group(x))

  def compute(self) -> torch.Tensor:
    return self._ungroup(self.buf.compute())

  def peek(self) -> torch.Tensor:
    return self._ungroup(self.buf.peek())

  def backfill(self, x: torch.Tensor, env_ids: torch.Tensor) -> None:
    self.buf.backfill(self._group(x), self._rows(env_ids))

  def reset(self, env_ids=None) -> None:
    self.buf.reset(None if env_ids is None else self._rows(env_ids))

  def set_lags(self, lags: torch.Tensor, env_ids=None) -> None:
    rows = self._rows(env_ids)
    lags = torch.as_tensor(lags, device=self.idx.device)
    if lags.ndim:
      lags = lags[:, None].expand(-1, self.g).reshape(-1)
    self.buf.set_lags(lags, rows)


_ADVANCED = ("_posture_q", "_posture_qd", "_lag_q", "_lag_qd", "_drive_qm", "_drive_int", "_drive_v", "_last_position_target",
             "_filtered_position_target", "_desired_velocity_target", "_elapsed_since_target_update", "_initialized",
             "_executed_position_target", "_raw_torque_peak", "_raw_torque_peak_kp", "_raw_torque_peak_kd")


@contextlib.contextmanager
def only_rows(entity, custom: list, env_ids: torch.Tensor):
  """After a reset the controls are computed once for the robots reset. compute() works on every robot and advances its motor state, so the
  others' state is put back: until 2026-12-24 one reset moved the motors of all robots by one physics step (12 to 50 % too fast in training)."""
  acts = [a for a in custom if isinstance(a, FiniteDifferencePdActuator)]
  own = [(a, k) for a in acts for k in _ADVANCED if isinstance(getattr(a, k, None), torch.Tensor)]
  own += [(entity, k) for k in ("_rhps1_deflection", "_rhps1_deflection_rate") if hasattr(entity, k)]
  cyl = getattr(entity, "_rhps1_cyl", None)
  own += [(cyl, k) for k in ("qm", "integral", "v")] if cyl is not None else []
  old = [getattr(o, k).clone() for o, k in own]
  yield
  for (o, k), v in zip(own, old):
    new = getattr(o, k)
    row = torch.zeros(new.shape[0], *[1] * (new.ndim - 1), dtype=torch.bool, device=new.device)
    row[env_ids] = True
    new = torch.where(row, new, v)
    if o is entity:
      getattr(o, k)[:] = new  # shared with the observations
    else:
      setattr(o, k, new)


def _per_target(vals: list, sizes: list[int], device: str):
  if all(v is None for v in vals):
    return None
  assert all(v is not None for v in vals), "mixed None in a fused parameter"
  return torch.cat([torch.full((sz,), float(v), device=device) for v, sz in zip(vals, sizes)])


def fuse(acts: list[FiniteDifferencePdActuator], num_envs: int, device: str) -> FiniteDifferencePdActuator:
  """Merge initialized actuators of one structure_key into a new one (children untouched)."""
  a0 = acts[0]
  sizes = [len(a.target_names) for a in acts]
  f = copy.copy(a0)
  f._target_names = [n for a in acts for n in a.target_names]
  f._target_ids_list = [i for a in acts for i in a._target_ids_list]
  f._target_ids = torch.cat([a._target_ids for a in acts])
  f._ctrl_ids = torch.cat([a._ctrl_ids for a in acts])
  f._global_ctrl_ids = torch.cat([a._global_ctrl_ids for a in acts])
  f._mjs_actuators = [m for a in acts for m in a._mjs_actuators]
  for name in _STATE:
    vals = [getattr(a, name, None) for a in acts]
    if vals[0] is None:
      assert all(v is None for v in vals), name
      continue
    setattr(f, name, torch.cat([v.clone() for v in vals], dim=-1))
  for name in _SCALARS:
    setattr(f, name, _per_target([getattr(a, name) for a in acts], sizes, device))
  for name in _RANGES:
    vals = [getattr(a, name) for a in acts]
    if vals[0] is None:
      setattr(f, name, None)
      continue
    setattr(f, name, (_per_target([v[0] for v in vals], sizes, device),
                      _per_target([v[1] for v in vals], sizes, device)))
  if a0._delay_buffer is not None:
    f._delay_buffer = GroupedDelay(a0._delay_buffer, sizes, num_envs, device)
  if a0.cfg.drive_cylinders:
    cyl = a0.entity._rhps1_cyl
    cyl.members = [m for m in cyl.members if m not in acts]
    cyl.register(f)
  f._fd_children = sizes
  return f


def fuse_entity_actuators(actuators: list, custom: list, num_envs: int, device: str) -> tuple[list, list]:
  """Replace groups of fusable custom actuators in both lists. Returns (actuators, custom)."""
  groups: dict[tuple, list] = {}
  for a in custom:
    if isinstance(a, FiniteDifferencePdActuator) and a._drive_qm is None:
      groups.setdefault(structure_key(a), []).append(a)
  repl = {}
  for g in groups.values():
    if len(g) > 1:
      f = fuse(g, num_envs, device)
      for a in g:
        repl[id(a)] = f
  def swap(lst):
    out, seen = [], set()
    for a in lst:
      r = repl.get(id(a), a)
      if id(r) not in seen:
        out.append(r)
        seen.add(id(r))
    return out
  return swap(actuators), swap(custom)
