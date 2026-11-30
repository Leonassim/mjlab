"""fd_fusion_check.py: the fused FiniteDifferencePdActuators must output exactly what the 15 originals do.

Shadow test on CPU: the env runs the original actuators; at every substep the fused ones (built from
clones of the initialized originals, own CylinderDrive copy) compute from the same command and state.
Action-delay lags are pinned to the same deterministic value per (env, original group) on both sides;
terminations are off so no reset resamples the randomized parameters. Prints the max |difference|.
  RHPS1 recipe env first: set -a; source scripts/stairs/tSeA.env; set +a
  .venv/bin/python scripts/tools/fd_fusion_check.py
"""
import copy
import os

import torch

os.environ.pop("RHPS1_FUSE_ACT", None)
from mjlab.actuator import fd_fusion  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

N, STEPS = int(os.environ.get("BENCH_N", "8")), int(os.environ.get("STEPS", "60"))
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
cfg.scene.num_envs = N
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
cfg.episode_length_s = 1e6
u = ManagerBasedRlEnv(cfg, device="cpu")
ent = u.scene["robot"]
u.reset()

# Pin the lags: lag(env, group) identical for an original child and its slot in the fused buffer.
groups: dict = {}
for a in ent._custom_actuators:
  groups.setdefault(fd_fusion.structure_key(a), []).append(a)
groups = [g for g in groups.values() if len(g) > 1]


def pin(buf, lag_of_row):
  rows = torch.arange(buf.batch_size)
  buf._sample_lags = lambda mask, b=buf: torch.where(mask, lag_of_row(rows) % (b.max_lag + 1), b._current_lags)


for g in groups:
  for gi, a in enumerate(g):
    if a._delay_buffer is not None:
      pin(a._delay_buffer, lambda r, gi=gi: 3 * r + 5 * gi + 1)

real_cyl = getattr(ent, "_rhps1_cyl", None)
shadow_cyl = None
if real_cyl is not None:
  shadow_cyl = copy.copy(real_cyl)
  for k, v in vars(real_cyl).items():
    if isinstance(v, torch.Tensor):
      setattr(shadow_cyl, k, v.clone())
  shadow_cyl.members, shadow_cyl._count = [], 0


class _cyl_swap:
  def __enter__(self):
    if shadow_cyl is not None:
      ent._rhps1_cyl = shadow_cyl
    self.d = [t.clone() for t in (getattr(ent, "_rhps1_deflection", None), getattr(ent, "_rhps1_deflection_rate", None)) if t is not None]

  def __exit__(self, *a):
    if real_cyl is not None:
      ent._rhps1_cyl = real_cyl
    if self.d:
      ent._rhps1_deflection.copy_(self.d[0]); ent._rhps1_deflection_rate.copy_(self.d[1])


def copy_delay(f, g):
  """Shadow buffer = the children's histories, lags and counters, row (env, group) = env * G + group."""
  gd = f._delay_buffer
  if gd is None:
    return
  cb = [a._delay_buffer for a in g]
  cbuf = [b._buffer for b in cb]
  if cbuf[0]._buffer is None:
    return
  ml = cbuf[0]._max_len
  data = torch.zeros((ml, N * gd.g, gd.s, 3))
  for gi, b in enumerate(cbuf):
    data.view(ml, N, gd.g, gd.s, 3)[:, :, gi, : b._buffer.shape[2]] = b._buffer
  gd.buf._buffer._buffer = data
  gd.buf._buffer._pointer = cbuf[0]._pointer
  for name in ("_num_pushes",):
    setattr(gd.buf._buffer, name, torch.stack([getattr(b, name) for b in cbuf], 1).reshape(-1))
  for name in ("_current_lags", "_step_count", "_needs_lag", "_phase_offsets"):
    setattr(gd.buf, name, torch.stack([getattr(b, name) for b in cb], 1).reshape(-1))


fused = []
with _cyl_swap():
  for g in groups:
    f = fd_fusion.fuse(g, N, "cpu")
    if f._delay_buffer is not None:
      G = f._delay_buffer.g
      pin(f._delay_buffer.buf, lambda r, G=G: 3 * (r // G) + 5 * (r % G) + 1)
    copy_delay(f, g)
    if os.environ.get("COMPILE_SHADOW") == "1":  # also check RHPS1_COMPILE_ACT's torch.compile
      f.compute = torch.compile(f.compute, dynamic=False)
    fused.append((f, g))

err = {id(f): 0.0 for f, _ in fused}
scale = {id(f): 0.0 for f, _ in fused}
orig_apply, orig_update = ent._apply_actuator_controls, ent.update


def apply(env_ids=None):
  orig_apply(env_ids)
  for f, _ in fused:
    with _cyl_swap():
      cmd = f.get_command(ent.data)
      cmd.reset_env_ids = env_ids
      cmd = f.apply_delay(cmd)
      out = f.compute(cmd)
    rows = slice(None) if env_ids is None else env_ids
    ref = u.sim.data.ctrl[:, f.global_ctrl_ids]
    d = (out[rows] - ref[rows]).abs().max().item()
    err[id(f)] = max(err[id(f)], d)
    scale[id(f)] = max(scale[id(f)], ref[rows].abs().max().item())


def update(dt):
  orig_update(dt)
  for f, _ in fused:
    f.update(dt)


ent._apply_actuator_controls, ent.update = apply, update
torch.manual_seed(0)
act = torch.zeros(N, u.action_manager.total_action_dim)
for _ in range(STEPS):
  u.step(act + 0.5 * torch.randn_like(act))
for f, g in fused:
  names = ", ".join(a.target_names[0] for a in g)
  print(f"fused {len(g)} actuators ({len(f.target_names)} joints: {names}): max |tau diff| {err[id(f)]:.3e} N.m, max |tau| {scale[id(f)]:.1f}")
