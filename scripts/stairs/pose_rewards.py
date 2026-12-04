"""pose_rewards.py climb.npz desc.npz: what the CURRENT reward (sourced env) pays for the statically feasible stair
poses (pose_gen.py), against freezing in front of the same edge in the default stance.

Per height in the npz (must be terrain levels), four pinned envs: climb pose on the first riser, climb freeze
(default stance, toes FREEZE_GAP before the riser), descent pose on the platform edge, descent freeze (default
stance, toes FREEZE_GAP back from the nosing). HOLD=kin rewrites the state every step (posture terms exact,
contact/torque terms approximate); HOLD=pd holds the pose with the matching action and lets physics run.
Prints each term's rate (/s) over the last half of HOLD_T, largest pose-vs-freeze gaps first.
"""
import math
import os
import sys
from dataclasses import asdict

import numpy as np
import torch

os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as ST  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
P = {k: np.load(f, allow_pickle=True) for k, f in zip(("climb", "desc"), sys.argv[1:3])}
HOLD = os.environ.get("HOLD", "kin")
HOLD_T = float(os.environ.get("HOLD_T", "1.0"))
FREEZE_GAP = float(os.environ.get("FREEZE_GAP", "0.03"))
hs = P["climb"]["h"]
lvls = [int(round((h - ST.H_RANGE[0]) / (ST.H_RANGE[1] - ST.H_RANGE[0]) * (ST.ROWS - 1))) for h in hs]
cells = [(i, lv, kind) for i, lv in enumerate(lvls) for kind in ("climb", "climb_freeze", "desc", "desc_freeze")]
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.episode_length_s = 1e9
cfg.curriculum = {}
cfg.scene.num_envs = len(cells)
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=None)
u = env.unwrapped
st, terrain, robot = u._stairs, u.scene.terrain, u.scene["robot"]
kinds = cfg.commands["motion"].stairs_kinds
col = kinds.index("up")
lv = torch.tensor([c[1] for c in cells])
terrain.terrain_levels[:] = lv
terrain.terrain_types[:] = col
terrain.env_origins[:] = terrain.terrain_origins[lv, col]
st.kind[:] = 1
st.is_stairs = st.kind > 0
st.pyr = st.is_stairs.clone()
st.tread[:] = cfg.commands["motion"].stairs_treads[col]
st.nsteps[:] = ST.NSTEPS
want = torch.tensor([c[2].startswith("climb") for c in cells])
st.mode_climb[:] = want
u.reset()
cmd = u.command_manager.get_term("motion")
for _ in range(30):
  bad = (st.climb != want).nonzero().flatten()
  if len(bad) == 0:
    break
  cmd._in_reset = True
  cmd._resample_command(bad)
  cmd._in_reset = False
assert bool((st.climb == want).all()), "mode pin failed"

jn = list(robot.joint_names)
N = len(cells)
qj = robot.data.default_joint_pos.clone()
root = robot.data.default_root_state.clone()
d_root_z = float(root[0, 2])  # default stance pelvis height over the sole plane
top = u.scene.env_origins[:, 2].cpu()


def quat_mul(a, b):
  w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
  return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


missing = set()
for e, (i, l, kind) in enumerate(cells):
  climb = kind.startswith("climb")
  uu = st.u[e].cpu()
  f = -uu if climb else uu
  left = torch.tensor([-f[1], f[0]])
  span = ST.PLATFORM / 2 + (ST.NSTEPS - 1) * float(st.tread[e])
  edge = st.center[e].cpu() + uu * (span if climb else ST.PLATFORM / 2)
  h = float(top[e]) / ST.NSTEPS
  assert abs(h - hs[i]) < 2e-3, f"level {l}: env step {h:.4f} vs pose {hs[i]:.4f}"
  z0 = 0.0 if climb else float(top[e]) - h  # feas z=0 plane in world
  yaw = math.atan2(float(f[1]), float(f[0]))
  qyaw = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
  if kind.endswith("freeze"):
    # default stance, toes FREEZE_GAP before the riser (climb) or back from the nosing (descent)
    x = -(0.129 + FREEZE_GAP)
    xy = edge + f * x
    z = d_root_z + (0.0 if climb else h)
    root[e, :3] = torch.tensor([float(xy[0]), float(xy[1]), z0 + z])
    root[e, 3:7] = torch.tensor(qyaw)
    qj[e] = robot.data.default_joint_pos[e]
  else:
    p = P["climb" if climb else "desc"]
    q = p["q"][i]
    x, y, z = q[0] - float(p["nose"]), q[1], q[2]
    xy = edge + f * x + left * y
    root[e, :3] = torch.tensor([float(xy[0]), float(xy[1]), z0 + z])
    root[e, 3:7] = torch.tensor(quat_mul(qyaw, list(q[3:7])))
    names, adr = list(p["names"]), list(p["adr"])
    for j, n in enumerate(jn):
      if n in names:
        qj[e, j] = float(q[adr[names.index(n)]])
      else:
        missing.add(n)
  root[e, 7:] = 0.0
if missing:
  print("joints left at default (not in the feas model):", sorted(missing))

act = u.action_manager.get_term("joint_pos")
tid = act._target_ids if hasattr(act, "_target_ids") else slice(None)
scale, offset = act._scale, act._offset
a_hold = ((qj[:, tid] - offset) / scale).clone() if HOLD == "pd" else None


def place():
  robot.write_root_state_to_sim(root)
  robot.write_joint_state_to_sim(qj, torch.zeros_like(qj))


place()
u.sim.forward()
_ch = list(robot.body_names).index("CHEST_P_LINK")
for e, c in enumerate(cells):
  g = robot.data.projected_gravity_b[e]
  fz = robot.data.body_link_pos_w[e, st.foot_ids, 2] - (0.0 if c[2].startswith("climb") else float(top[e]) - float(top[e]) / ST.NSTEPS)
  print(f"  {c[2]:13s} lvl {c[1]}: pelvis pitch {math.degrees(math.asin(float(g[0]))):+.1f} roll {math.degrees(math.asin(float(g[1]))):+.1f}"
        f" | foot z over the lower plane {100 * fz[0]:.1f} / {100 * fz[1]:.1f} cm | load {st.load[e, 0]:.0f} / {st.load[e, 1]:.0f} N")
rm = u.reward_manager
names = list(rm.active_terms)
K = int(HOLD_T / u.step_dt)
acc = torch.zeros(N, len(names))
n = 0
z_start = robot.data.root_link_pos_w[:, 2].clone()
for k in range(K):
  a = a_hold if a_hold is not None else ((robot.data.joint_pos[:, tid] - offset) / scale)
  with torch.no_grad():
    env.step(a)
  if HOLD == "kin":
    place()
  if k >= K // 2:
    acc += rm.term_rewards.cpu() / u.step_dt
    n += 1
acc /= n
print("on_st", st.on_st.int().tolist(), "load", [[round(float(x)) for x in r] for r in st.load], "pyr", st.pyr.int().tolist())
drift = (robot.data.root_link_pos_w[:, 2] - z_start).abs()
print(f"HOLD={HOLD} {HOLD_T}s, pelvis z drift max {100 * float(drift.max()):.1f} cm; rates /s, last half")
for i, l in enumerate(lvls):
  ix = {c[2]: e for e, c in enumerate(cells) if c[0] == i}
  print(f"== level {l} (step {100 * hs[i]:.1f} cm) | totals: " + "  ".join(f"{k} {float(acc[e].sum()):+.1f}" for k, e in ix.items()))
  for a, b in (("climb", "climb_freeze"), ("desc", "desc_freeze")):
    d = acc[ix[a]] - acc[ix[b]]
    print(f"   {a} pose vs freeze, worst gaps:")
    for j in np.argsort(d.numpy())[:8]:
      if d[j] < -0.5:
        print(f"     {names[j]:28s} pose {float(acc[ix[a], j]):+8.2f}  freeze {float(acc[ix[b], j]):+8.2f}  gap {float(d[j]):+8.2f}")
if os.environ.get("ALL") == "1":
  print("term".ljust(30) + "".join(f"{c[2][:6]}{c[1]:>3d}".rjust(11) for c in cells))
  for j, nm in enumerate(names):
    print(nm.ljust(30) + "".join(f"{float(acc[e, j]):+11.2f}" for e in range(N)))
