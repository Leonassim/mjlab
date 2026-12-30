"""G1 climbing 50 cm wide steps with a wrong map: where the heel lands against the falls (second robot of the map error question).
g1_maperr.py <ckpt.pt> <label> [out.csv]   each robot climbs a pit of 5 or 6 levels straight ahead with one constant error: the steps drawn EX cm too close, and what stands above its
lowest foot drawn EZ cm too high. One csv line per level climbed: label, ex, ez, step height, level, worst overhang of the heel in cm, fall within 3 s (1/0), landings, capture point ahead
of the heel (cm) when the other foot leaves the ground after the first of them. The median of the last figure with a right map is the overhang expected to cost half of the landings.
out_supports.csv: one line per time the other foot leaves after such a landing: label, vx, ex, ez, step height, overhang, capture point inside the edge (cm), swing time of the other foot (s),
where its heel lands past the edge (cm), height of the centre of mass (m), fall within 3 s, first time it touches anything with 5 % of the weight (s) and where (cm past the edge):
a foot that only leans on the ground is no landing, but it helps. PER robots per error and height, SECS, VX by environment."""
import csv, os, sys
from dataclasses import asdict

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains.config import pyramid_stairs_inv

CKPT, LABEL, OUT = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
PER, SECS, VX = int(os.environ.get("PER", 12)), float(os.environ.get("SECS", 9)), float(os.environ.get("VX", 0.5))
ERRS = [tuple(float(v) for v in e.split(",")) for e in os.environ.get("ERRS", "0,0 5,0 -5,0 0,-2 0,-1 0,1 0,2").split()]
HEEL, TOE, SOLE, RES, ROWS = -0.064, 0.142, -0.035, 0.005, 4
T = "Mjlab-Velocity-Blocks-Unitree-G1"

torch.manual_seed(1); np.random.seed(1)
cfg = load_env_cfg(T, play=True)
gen = cfg.scene.terrain.terrain_generator
gen.curriculum, gen.num_rows, gen.num_cols, gen.border_width, gen.seed = True, ROWS, 1, 5.0, 1
gen.sub_terrains = {"up": pyramid_stairs_inv(proportion=1.0, step_height_range=(0.04, 0.12), step_width=0.5, platform_width=1.5, border_width=0.5)}
cfg.scene.num_envs = N = len(ERRS) * ROWS * PER
for e in ("randomize_terrain", "push_robot"): cfg.events.pop(e, None)
cfg.events["reset_base"].params["pose_range"] = {"x": (-0.25, 0.25), "y": (-0.1, 0.1), "yaw": (-0.05, 0.05)}
tw = cfg.commands["twist"]
tw.rel_standing_envs, tw.rel_heading_envs, tw.resampling_time_range = 0.0, 1.0, (1e6, 1e6)
tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z, tw.ranges.heading = (VX, VX), (0.0, 0.0), (-0.5, 0.5), (0.0, 0.0)
scan = cfg.observations["actor"].terms["height_scan"]; right = scan.func
err = torch.tensor([ERRS[i // (ROWS * PER)] for i in range(N)]) / 100; row = torch.arange(N) // PER % ROWS
prof = None

def ground(x, ids=slice(None)):  # height of the terrain at world x [N, K], on the centre line of each robot's pit
  i = ((x - u.scene.terrain.env_origins[ids, 0:1] + 4) / RES).round().long().clamp(0, prof.shape[1] - 1)
  return torch.gather(prof[row[ids]], 1, i)

def wrong(env, sensor_name, **kw):
  if prof is None: return right(env, sensor_name=sensor_name, **kw)
  d = env.scene[sensor_name].data; x = d.hit_pos_w[..., 0]; low = ground(env.scene["robot"].data.body_link_pos_w[:, FEET, 0]).amin(1, keepdim=True)
  h = ground(x + err[:, :1]); h = h + err[:, 1:] * (h > low + 0.02)
  return d.frame_pos_w[:, 0, 2:3] - h - kw.get("offset", 0.0)

scan.func = wrong
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu")); u = env.unwrapped; rob = u.scene["robot"]; dt = u.step_dt
FEET = [rob.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
t = u.scene.terrain; t.terrain_levels[:] = row; t.terrain_types[:] = 0; t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
m = u.sim.mj_model; d = mujoco.MjData(m); mujoco.mj_forward(m, d); body = m.body("terrain").id if "terrain" in [m.body(i).name for i in range(m.nbody)] else m.body("terrain/terrain").id
geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]; top = np.full((ROWS, int(8 / RES) + 1), -9.0)
for r in range(ROWS):  # boxes only: highest top face under each point of the centre line
  o = t.terrain_origins[r, 0].numpy(); xs = o[0] - 4 + np.arange(top.shape[1]) * RES
  for g in geoms:
    c, s = d.geom_xpos[g], m.geom_size[g]
    if abs(c[1] - o[1]) <= s[1]: k = np.abs(xs - c[0]) <= s[0]; top[r, k] = np.maximum(top[r, k], c[2] + s[2])
prof = torch.tensor(top, dtype=torch.float32)
runner = load_runner_cls(T)(env, asdict(load_rl_cfg(T)), device="cpu")
if CKPT != "none": runner.load(CKPT, load_cfg={"actor": True}, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
env.reset(); obs = env.get_observations()
s = u.scene["terrain_scan"].data; diff = (ground(s.hit_pos_w[..., 0]) - s.hit_pos_w[..., 2]).abs()
steps = [(prof[r].diff().abs() > 0.02).sum().item() for r in range(ROWS)]; H = [prof[r].diff().max().item() * 100 for r in range(ROWS)]
print(f"MAPCHECK median {diff.median()*100:.2f} cm, share off by more than 1 cm {(diff > 0.01).float().mean():.3f}; edges per pit {steps}, step cm {[round(h, 1) for h in H]}; {N} robots")
W = 9.81 * float(m.body_subtreemass[m.body("robot/pelvis").id]); fs = u.scene["feet_ground_contact"]
alive = torch.ones(N, dtype=torch.bool); air = torch.zeros(N, 2); level = ground(rob.data.body_link_pos_w[:, FEET, 0]); land = []; carry = []; wait = {}; fall = torch.full((N,), 1e9); far = torch.zeros(N)
com = lambda: rob.data.data.subtree_com[:, rob.data.indexing.root_body_id].clone()  # whole robot
c0 = com(); fp = torch.zeros(N, 2); last_foot = torch.full((N,), -1); idx = torch.full((N,), -1); capt = {}; flat = []  # idx: line of land that waits for the lift of the other foot
pts = torch.arange(HEEL, TOE + 1e-6, RES)
for k in range(int(SECS / dt)):
  with torch.inference_mode(): obs, *_ = env.step(policy(obs))
  dead = u.termination_manager.terminated & alive; fall[dead] = k * dt; alive &= ~dead
  f = fs.data.force.reshape(N, 2, -1).norm(dim=-1); pos, q = rob.data.body_link_pos_w[:, FEET], rob.data.body_link_quat_w[:, FEET]
  ax = torch.stack([1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2), 2 * (q[..., 1] * q[..., 3] + q[..., 0] * q[..., 2])], -1)  # x part of the foot's x and z axes
  far = torch.where(alive, torch.maximum(far, rob.data.root_link_pos_w[:, 0] - t.env_origins[:, 0]), far)
  c1 = com(); cp = c1[:, 0] + (c1[:, 0] - c0[:, 0]) / dt / torch.sqrt(9.81 / (c1[:, 2] - pos[..., 2].amin(1)).clamp(min=0.3)); c0 = c1
  for i, n in wait.items():
    c, o = carry[n], 1 - carry[n][1]
    if c[9] != c[9] and f[i, o] > 0.05 * W: c[9], c[10] = k * dt - c[2], 100 * ((pos[i, o, 0] + ax[i, o, 0] * HEEL).item() - c[4])
  for j in range(2):
    hit = alive & (f[:, j] > 0.5 * W) & (air[:, j] > 0.1)
    if hit.any():
      x = pos[:, j, :1] + ax[:, j, :1] * pts + ax[:, j, 1:] * SOLE; h = ground(x); hi = h.amax(1); first = (h >= hi[:, None] - 0.015).float().argmax(1); over = first * RES * ax[:, j, 0] * 100
      last_foot[hit] = j; idx[hit] = -1
      for i in torch.nonzero(hit & (hi > level[:, j] + 0.02)).flatten().tolist(): idx[i] = len(land); land.append((i, round(hi[i].item(), 3), k * dt, over[i].item(), (pos[i, j, 0] + ax[i, j, 0] * HEEL).item() + over[i].item() / 100))
      for i in [i for i in torch.nonzero(hit).flatten().tolist() if i in wait and carry[wait[i]][1] != j]: c = carry[wait.pop(i)]; c[5], c[6] = k * dt - c[2], 100 * ((pos[i, j, 0] + ax[i, j, 0] * HEEL).item() - c[4])
      level[hit, j] = hi[hit]
    air[:, j] = torch.where(f[:, j] > 0.5 * W, 0.0, torch.where(f[:, j] < 5, air[:, j] + dt, air[:, j]))
  for j in range(2):  # the other foot leaves while foot j, the last one that landed, carries
    for i in torch.nonzero(alive & (f[:, 1 - j] < 5) & (fp[:, 1 - j] >= 5) & (f[:, j] > 0.3 * W) & (last_foot == j)).flatten().tolist():
      v = 100 * (cp[i] - pos[i, j, 0] - ax[i, j, 0] * HEEL - ax[i, j, 1] * SOLE).item()
      if idx[i] >= 0:
        n = int(idx[i])
        if n not in capt: capt[n] = v; wait[i] = len(carry); carry.append([i, j, k * dt, 100 * (cp[i].item() - land[n][4]), land[n][4], float("nan"), float("nan"), land[n][3], (c1[i, 2] - pos[i, j, 2] - SOLE).item(), float("nan"), float("nan")])
      else: flat.append(v)
  fp = f.clone()
rows = []; by = {}
for n, (i, z, tm, o, _) in enumerate(land): by.setdefault((i, z), []).append((tm, o, capt.get(n, float("nan"))))
for (i, z), L in by.items():
  nxt = min([tm for (a, b), M in by.items() if a == i and b > z + 0.02 for tm, *_ in M], default=1e9); last = max(l[0] for l in L)
  rows.append((LABEL, *[round(v * 100, 1) for v in err[i].tolist()], round(H[row[i]], 1), z, round(max(l[1] for l in L), 1), int(fall[i] < nxt and fall[i] - last < 3), len(L), round(L[0][2], 1)))
if OUT:
  new = not os.path.exists(OUT)
  with open(OUT, "a", newline="") as fo:
    w = csv.writer(fo); new and w.writerow("label ex_cm ez_cm step_cm level_m overhang_cm fell landings point_ahead_of_heel_cm".split()); w.writerows(rows)
S = [(LABEL, VX, *[round(v * 100, 1) for v in err[i].tolist()], round(H[row[i]], 1), round(o, 1), round(m, 1), round(T, 2), round(w, 1), round(h, 2), int(0 < fall[i] - tk < 3), round(tt, 2), round(tw, 1)) for i, j, tk, m, _, T, w, o, h, tt, tw in carry]
if OUT:
  o2 = OUT.replace(".csv", "_supports.csv"); new = not os.path.exists(o2)
  with open(o2, "a", newline="") as fo: w = csv.writer(fo); new and w.writerow("label vx ex_cm ez_cm step_cm overhang_cm inside_cm swing_s lands_past_edge_cm com_m fell touch_s touch_past_edge_cm".split()); w.writerows(S)
Z = np.array([r[1:11] for r in S], dtype=float).reshape(-1, 10)
for lo, hi in ((-40, -12), (-12, -9), (-9, -6), (-6, -3), (-3, 0), (0, 3), (3, 6), (6, 10), (10, 40)):
  a = Z[(Z[:, 5] >= lo) & (Z[:, 5] < hi)]
  if len(a): print(f"G1MARGIN {LABEL} vx {VX} inside {lo}..{hi} cm: {int(a[:, 9].sum())} falls of {len(a)}, other foot put back behind the edge {int((a[:, 7] < -10).sum())}, swing {np.nanmedian(a[:, 6]):.2f} s, its heel lands {np.nanmedian(a[:, 7]):.0f} cm past the edge")
if len(Z): print(f"G1SWING {LABEL} vx {VX} swing time median {np.nanmedian(Z[:, 6]):.2f} s (tenths {np.nanpercentile(Z[:, 6], 10):.2f} {np.nanpercentile(Z[:, 6], 90):.2f}), centre of mass {np.median(Z[:, 8]):.2f} m, exp(T/tau) {np.exp(np.nanmedian(Z[:, 6]) * np.sqrt(9.81 / np.median(Z[:, 8]))):.1f}")
R = np.array([(*r[1:7], r[8]) for r in rows], dtype=float).reshape(-1, 7)
for e in ERRS:
  a = R[(R[:, 0] == e[0]) & (R[:, 1] == e[1])]; me = (err * 100 - torch.tensor(e)).abs().sum(1) < 1e-3
  med = f"overhang median {np.median(a[:, 4]):.1f}, 90 % {np.percentile(a[:, 4], 90):.1f} cm" if len(a) else "no level climbed"
  print(f"G1ERR {LABEL} ex {e[0]:+.0f} ez {e[1]:+.0f}: fell {int((fall[me] < 1e9).sum())} of {int(me.sum())}, climbed {len(a)} levels, went {far[me].median():.1f} m, {med}")
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 18), (18, 21)):
  a = R[(R[:, 4] >= lo) & (R[:, 4] < hi)]; print(f"G1HEEL {LABEL} {lo}-{hi} cm: {int(a[:, 5].sum())} falls of {len(a)}") if len(a) else None
ok = R[(R[:, 0] == 0) & (R[:, 1] == 0) & np.isfinite(R[:, 6])]
if len(ok): print(f"G1POINT {LABEL} capture point ahead of the heel at the lift of the other foot, right map: on a higher level {np.median(ok[:, 6]):.1f} cm (tenths {np.percentile(ok[:, 6], 10):.1f} {np.percentile(ok[:, 6], 90):.1f}, n {len(ok)}), " + " ".join(f"step {h:.0f}: {np.median(ok[ok[:, 2] == h, 6]):.1f}" for h in np.unique(ok[:, 2])) + f"; level steps {np.median(flat):.1f} (n {len(flat)})")
y, h = R[:, 5], R[:, 4]
if 5 < y.sum() < len(y) - 5:  # overhang that costs half of the landings, logistic fit
  X = np.c_[np.ones(len(y)), h]; w = np.zeros(2)
  for _ in range(60): p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); w += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2), X.T @ (y - p))
  print(f"G1HALF {LABEL} half of the landings end in a fall at {-w[0] / w[1]:.1f} cm of overhang (slope {w[1]:.2f} per cm)")
print("G1DONE", LABEL)
