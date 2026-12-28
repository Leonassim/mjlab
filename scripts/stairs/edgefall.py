"""Lone block 6.5 cm high and 40 cm long, 40 cm wide on the field columns and 1 m on the slope columns, met straight ahead with a sideways offset: how many approaches end in a fall,
and which landings do (cm of the sole over the void at a side, behind the front edge), read as in mc_mujoco (logs/stairs_runs/touch/touch.py).
Then the steps down behind the block against the flat steps: gap between the soles, capture point outside of the ankle of the foot that has landed when the other one leaves, time this one stays in the air.
  GATE_ENV=scripts/stairs/recipe.env THREADS=4 bash scripts/stairs/probe.sh edgefall.py --onnx x.onnx -- RHPS1_STAIRS_FRAC=0 RHPS1_STAIRS_OBST_FRAC=0.999 RHPS1_STAIRS_OBST_SPAWN=1.2
"""
import argparse, collections, math
import mujoco, numpy as np, onnxruntime as ort, torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.tracking.config.rhps1 import stairs as ST

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--envs", type=int, default=96)
ap.add_argument("--secs", type=float, default=30)
ap.add_argument("--h", type=float, default=0.065)
ap.add_argument("--widths", default="0.4,1.0")
ap.add_argument("--label", default="EDGE")
a = ap.parse_args()
L2, W2 = 0.2, [float(w) / 2 for w in a.widths.split(",")]


def block(self, difficulty, spec, rng):
  body, geoms = spec.body("terrain"), []
  if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in body.geoms):
    geoms.append(ST.TerrainGeometry(geom=body.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01))))
  cx, cy = self.size[0] / 2, self.size[1] / 2
  g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(L2, W2[int(bool(self.gable))], a.h / 2), pos=(cx, cy, a.h / 2))
  geoms.append(ST.TerrainGeometry(geom=g))
  return ST.TerrainOutput(origin=np.array((cx, cy, 0.0)), geometries=geoms)


ST.ObstacleFieldCfg.function = block
TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
torch.manual_seed(7)
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs, cfg.seed = a.envs, 7
load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u, N = env.unwrapped, a.envs
st = u._stairs
so = ort.SessionOptions()
so.intra_op_num_threads = 2
ses = ort.InferenceSession(a.onnx, so)
inp = ses.get_inputs()[0]


def play(x):
  x = x.numpy()
  if isinstance(inp.shape[0], int):
    return torch.from_numpy(np.concatenate([ses.run(None, {inp.name: r[None]})[0] for r in x]))
  return torch.from_numpy(ses.run(None, {inp.name: x})[0])


P = torch.tensor([(x, y, -0.10) for x in np.linspace(-0.1025, 0.1325, 9) for y in np.linspace(-0.05, 0.05, 5)], dtype=torch.float32)
half = torch.tensor(W2)[st.gable.long()]
lands, falls, cross, steps = [], [], [], []
turn = {}  # robot -> [step, foot, down, gap, outside, step of the lift, time in the air]
air, wait = torch.zeros(N, 2, dtype=torch.bool), torch.full((N, 2), -1)
px = torch.full((N,), 9.0)
obs = env.get_observations()
T = int(a.secs / u.step_dt)
for k in range(T):
  obs, _, done, _ = env.step(play(obs["actor"].float()))
  rob = u.scene["robot"].data
  c = u.scene.env_origins[:, :2]
  f = -torch.sign(st.u[:, 0])  # walks along +x or -x
  p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  S = p[:, :, None] + ST._rotate(q[:, :, None].expand(-1, -1, len(P), -1), P.expand(N, 2, len(P), 3))
  X, Y = (S[..., 0] - c[:, None, None, 0]) * f[:, None, None], (S[..., 1] - c[:, None, None, 1]) * f[:, None, None]
  root = rob.root_link_pos_w
  rx, ry = (root[:, 0] - c[:, 0]) * f, (root[:, 1] - c[:, 1]) * f
  fell = done.bool() & u.termination_manager.terminated
  for i in torch.where((rx > -L2) & (px <= -L2) & ~done.bool())[0].tolist():
    cross.append((i, k, 100 * float(ry[i])))
  px = torch.where(done.bool(), torch.full_like(px, 9.0), rx)
  falls += [(i, k) for i in torch.where(fell)[0].tolist()]
  now = st.load <= 10.0
  wait = torch.where(~now & air, 2, torch.where(wait > 0, wait - 1, torch.where(wait == 0, -1, wait)))
  wait[done.bool()] = -1
  hb = half[:, None]
  on = (S[..., 2].mean(-1) > 0.5 * a.h) & (X.amax(-1) > -L2) & (X.amin(-1) < L2) & (Y.amax(-1) > -hb) & (Y.amin(-1) < hb)
  side = 100 * torch.maximum(torch.relu(Y.amax(-1) - hb), torch.relu(-hb - Y.amin(-1)))
  heel = 100 * torch.relu(-L2 - X.amin(-1))
  for i, j in torch.nonzero((wait == 0) & ~now & on).tolist():
    lands.append((i, k, float(side[i, j]), float(heel[i, j])))
  low, high = S[..., 2].mean(-1) < 0.01, S[..., 2].mean(-1) > 0.5 * a.h
  h2 = (ST._com(u)[:, None, 2] - S[..., 2].mean(-1)).clamp(min=0.4)
  cp = ST._com(u)[:, None, :2] + st.com_vel[:, None, :2] / torch.sqrt(9.81 / h2)[..., None]
  ax = ST._rotate(q, torch.tensor((0.0, 1.0, 0.0)).expand(N, 2, 3))[..., :2] * torch.tensor((1.0, -1.0))[None, :, None]  # outwards
  ax = ax / ax.norm(dim=-1, keepdim=True)
  for i in torch.where(done.bool())[0].tolist():
    if i in turn:
      steps.append((i, *turn.pop(i)))
  for i, j in torch.nonzero((wait == 0) & ~now & low).tolist():
    if i in turn and turn[i][5] >= 0 and j != turn[i][1]:
      turn[i][6] = (k - 2 - turn[i][5]) * u.step_dt
    if i in turn:
      steps.append((i, *turn.pop(i)))
    if low[i, 1 - j] or high[i, 1 - j]:
      gap = 100 * float((S[i, j, :, :2] @ ax[i, j]).min() - (S[i, 1 - j, :, :2] @ ax[i, j]).max())
      turn[i] = [k, j, bool(high[i, 1 - j]), gap, None, -1, None]
  for i, e in turn.items():
    if e[5] < 0 and now[i, 1 - e[1]]:
      e[5], e[4] = k, 100 * float((cp[i, e[1]] - p[i, e[1], :2]) @ ax[i, e[1]])
  air = now & ~done.bool()[:, None]

dt, wide = u.step_dt, st.gable.tolist()
soon = lambda i, k, s: any(i == m and 0 <= n - k <= s / dt for m, n in falls)  # noqa: E731
for w in (False, True):
  W = 200 * W2[int(w)]
  n = max(1, sum(x == w for x in wide))
  print(f"{a.label} | block {W:.0f} cm wide | {n} robots, {a.secs:.0f} s, falls {sum(wide[i] == w for i, _ in falls)} | approaches, falls within 4 s, by sideways offset of the pelvis at the front edge: "
        + " ".join(f"{lo}-{hi} cm {sum(e)}/{len(e)}" for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 25), (25, 60)) for e in [[soon(i, k, 4) for i, k, o in cross if wide[i] == w and lo <= abs(o) < hi]]))
  C = collections.defaultdict(list)
  for i, k, s, h in lands:
    if wide[i] == w:
      C["side " + ("0-2" if s < 2 else "2-5" if s < 5 else "5-8" if s < 8 else ">8"), "heel " + ("0-4" if h < 4 else "4-10" if h < 10 else ">10")].append(soon(i, k, 1.5))
  for e in sorted(C):
    print(f"{a.label} | {W:.0f} cm | {e[0]:9s} {e[1]:9s} landings {len(C[e]):4d}  fall within 1.5 s {sum(C[e]):3d} = {np.mean(C[e]):.0%}")
  for down in (False, True):
    e = [(g, o, r, soon(i, k, 2.5)) for i, k, j, d, g, o, l, r in steps if wide[i] == w and d == down and o is not None]
    if not e:
      continue
    m = lambda v: "/".join(f"{x:.1f}" for x in np.percentile(v, (10, 50, 90))) if len(v) else "-"  # noqa: E731
    print(f"{a.label} | {W:.0f} cm | {'step down' if down else 'flat step'} n {len(e)} | tenths and median: gap between the soles {m([x[0] for x in e])} cm, capture point outside of the ankle {m([x[1] for x in e])} cm, "
          f"other foot in the air {np.median([x[2] for x in e if x[2] is not None] or [0]):.2f} s | fall within 2.5 s {sum(x[3] for x in e)} | by capture point: "
          + " ".join(f"{lo}..{hi} {sum(x[3] for x in e if lo <= x[1] < hi)}/{sum(lo <= x[1] < hi for x in e)}" for lo, hi in ((-20, 0), (0, 2), (2, 4), (4, 6), (6, 9), (9, 30))))
print(f"{a.label} DONE")
