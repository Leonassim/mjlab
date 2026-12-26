"""mapfuse.py <capture prefix> <t0> <t1>: replay real depth images over a known block (40 x 40 cm, 6.5 cm) and score ways of merging them.
Truth: the 40 x 40 cm square that fits the raised points best in the odometry frame. Error at each image, on the cells the policy will need, by distance left to the edge.
  today: camera pose of 2026-12-24, half of each new image | level: tilt and height of each image set on the floor it sees (ridge prior 0.7 deg, 1.5 cm)
  weigh: every image kept, weight by range and incidence, slow forgetting | both
  far: an image counts less the closer it is taken (the block reads 1 to 2 cm low under 0.6 m, measured on the three captures), so a good reading from 1 m is kept"""
import sys, glob, os, importlib.util, numpy as np
sys.argv, A = [sys.argv[0]], sys.argv[1:]
sp = importlib.util.spec_from_file_location("rv", os.path.expanduser("~/src/rl_controller/scripts/vision/rhps1_vision.py")); rv = importlib.util.module_from_spec(sp); sp.loader.exec_module(rv)
t0, t1 = float(A[1]), float(A[2]); R5 = .05; H0 = .065
cam = object.__new__(next(c for c in vars(rv).values() if isinstance(c, type) and hasattr(c, "frames"))); cam.edge = .05
cR, ct = rv.rpy_mat(1.48204, -.00503, -1.57088), np.array([.119, .0017, .1875])
F = []
for f in sorted(glob.glob(os.path.expanduser(A[0]) + "*.npz")):
  q = np.load(f); rays = (q["rays_x"], q["rays_y"])
  for k in np.where((q["t"] > t0) & (q["t"] < t1))[0]:
    Rh, th = rv.pose_rt(q["head"][k]); c = Rh @ ct + th; pc = cam.points(q["depth"][k].copy(), rays, q["mask"])
    if len(pc) > 300: F.append((q["t"][k], c, pc @ (Rh @ cR).T + c, q["pelvis"][k]))
F.sort(key=lambda x: x[0]); print(f"{os.path.basename(A[0])}: {len(F)} images, {F[-1][0]-F[0][0]:.1f} s, largest gap {max(np.diff([x[0] for x in F])):.2f} s")
def level(c, p):
  z0 = np.percentile(p[:, 2], 25); w = np.abs(p[:, 2] - z0) < .03; o = p[:, :2] - c[:2]; pr = np.diag([1 / np.radians(.7) ** 2, 1 / np.radians(.7) ** 2, 0]) * .006 ** 2
  for _ in range(4):
    M = np.c_[o[w], np.ones(w.sum())]; s = min(1, 400 / w.sum()); x = np.linalg.solve(M.T @ M * s + pr, M.T @ p[w, 2] * s); r = p[:, 2] - np.c_[o, np.ones(len(o))] @ x; w = np.abs(r) < .015
  return np.c_[p[:, :2], r]
raw0 = [np.c_[p[:, :2], p[:, 2] - np.percentile(p[:, 2], 25)] for _, c, p, _ in F]; lev = [level(c, p) for _, c, p, _ in F]
P = np.vstack([l[(l[:, 2] > .035) & (l[:, 2] < .10)][::3] for l in lev]); Z = np.vstack([l[np.abs(l[:, 2]) < .02][::9] for l in lev])
# square: most raised points inside, fewest floor points inside
med = np.median(P[:, :2], 0); best = (-1e9,)
def score(x, y, a):
  C, S = np.cos(a), np.sin(a); ins = lambda Q: (np.abs(C * (Q[:, 0] - x) + S * (Q[:, 1] - y)) < .2) & (np.abs(-S * (Q[:, 0] - x) + C * (Q[:, 1] - y)) < .2)
  return ins(P).mean() - 1.5 * ins(Z).sum() / max(1, len(P))
g = (*med, 0.)
for st, sa, n in ((.06, .26, 4), (.02, .09, 3), (.007, .03, 3)):
  c_ = [(score(g[0] + i * st, g[1] + j * st, g[2] + k * sa), g[0] + i * st, g[1] + j * st, g[2] + k * sa) for i in range(-n, n + 1) for j in range(-n, n + 1) for k in range(-3, 4)]; g = max(c_)[1:]
X, Y, an = g; C, S = np.cos(an), np.sin(an); print(f"square at {X:.2f} {Y:.2f} m, {np.degrees(an):.0f} deg, holds {100*score(X,Y,an):.0f} % of the raised points net of floor")
def near(xy): # signed distance to the border of the square, > 0 inside
  u, v = C * (xy[:, 0] - X) + S * (xy[:, 1] - Y), -S * (xy[:, 0] - X) + C * (xy[:, 1] - Y); return .2 - np.maximum(np.abs(u), np.abs(v))
N = 120; o0 = np.floor((np.array([X, Y]) - 3) / R5); cc = (np.stack(np.meshgrid(np.arange(N), np.arange(N), indexing="ij"), -1).reshape(-1, 2) + o0 + .5) * R5; sd = near(cc)
FG = {2: .995, 3: .98}
def run(pts, weigh):
  h, w = np.full(N * N, np.nan), np.zeros(N * N); out = []
  for (t, c, _, pel), p in zip(F, pts):
    i = (np.floor(p[:, :2] / R5) - o0).astype(int); ok = ((i >= 0) & (i < N)).all(1); s = i[ok, 0] * N + i[ok, 1]; q = p[ok]; n = np.bincount(s, None, N * N); hit = n > 2; m = np.bincount(s, q[:, 2], N * N) / np.maximum(n, 1)
    if weigh:
      r = np.linalg.norm(cc - c[:2], axis=1); Rg = np.hypot(r, .84 + .5); sg = .004 + .012 * (r / Rg) ** 2 * Rg / (1.34 / Rg) * .5; ww = np.where(hit, 1 / sg ** 2, 0); w *= .97
      if weigh > 1: ww = np.where(hit, 1 / (.004 ** 2 + np.interp(r, (.45, .6, .75, .95, 1.2), (.020, .015, .010, .005, 0)) ** 2 + (.004 * np.maximum(0, r - 1.6)) ** 2), 0); w /= .97; w *= FG[weigh]
      h = np.where(hit, np.where(w > 0, (np.nan_to_num(h) * w + m * ww) / np.maximum(w + ww, 1e-9), m), h); w += ww
    else: h = np.where(hit, np.where(np.isnan(h), m, .5 * h + .5 * m), h)
    d = -near(pel[None, :2])[0]; out.append((d, h.copy()))
  return out
def table(name, out):
  s = f"{name:6s}"
  for a, b in ((.7, 2.), (.45, .7), (-.1, .45)):
    E = [(h[sd > .035], h[sd < -.035], h[np.abs(sd) < .02]) for d, h in out if a < d < b]
    if len(E) < 3: s += " | -"; continue
    fl = [np.nanmedian(e[1]) for e in E]; B = np.array([np.nanmedian(e[0]) - f for e, f in zip(E, fl)]) - H0; W = np.array([np.nanmean(np.abs(e[0] - f - H0) > .015) for e, f in zip(E, fl)])
    G = np.array([np.nanstd(e[1][np.abs(e[1] - f) < .05]) for e, f in zip(E, fl)]); s += f" | {len(E):3d} im: block {100*np.nanmean(B):+.1f} +- {100*np.nanstd(B):.1f} cm, cells off by >1.5 cm {100*np.nanmean(W):.0f} %, floor sd {100*np.nanmean(G):.1f}"
  print(s)
print("       | edge further than 0.7 m from the pelvis | 0.45-0.7 m | closer than 0.45 m, where the foot is lifted")
for nm, pts, w in (("today", raw0, 0), ("level", lev, 0), ("weigh", raw0, 1), ("both", lev, 1), ("far", raw0, 2), ("farlev", lev, 2), ("far.98", raw0, 3)):
  z = [np.c_[p[:, :2], q[:, 2]] for (_, _, q, _), p in zip(F, pts)] if nm in ("today", "weigh", "far", "far.98") else pts
  table(nm, run(z, w))

# the program itself, replayed
for nm, ff in (("P old", False), ("P far", True)):
  hm = rv.HeightMap(far_first=ff); out = []
  for (t, c, p, pel) in F:
    hm.centre = pel[:2]; hm.write(p, False, cam_xy=c[:2]); og, h = hm.grid(); g_ = np.round(og / R5 - o0).astype(int); full = np.full((N, N), np.nan); h = h.reshape(hm.n, hm.n)
    a, b = np.maximum(g_, 0), np.minimum(g_ + hm.n, N); full[a[0]:b[0], a[1]:b[1]] = h[a[0] - g_[0]:b[0] - g_[0], a[1] - g_[1]:b[1] - g_[1]]; out.append((-near(pel[None, :2])[0], full.ravel()))
  table(nm, out)
  # where the map puts the four sides of the square: signed distance to the true border of the cells at half height (+: map larger than the block)
  for a, b in ((.7, 2.), (.45, .7), (-.1, .45)):
    e = []
    for d, h in out:
      if not a < d < b: continue
      f = np.nanmedian(h[sd < -.035]); up = (h - f) > H0 / 2; k = np.isfinite(h); area = (up & k & (sd > -.12)).sum() * R5 ** 2 + (~k & (sd > 0)).sum() * R5 ** 2; e.append((np.sqrt(area) - .4) / 2)
    if e: print(f"   {nm} sides, edge {a}-{b} m: {100*np.mean(e):+.1f} cm each side (sd {100*np.std(e):.1f})")
# a block that appears then goes away 0.8 m ahead: images needed
hm = rv.HeightMap(far_first=True); gx = np.stack(np.meshgrid(np.arange(.5, 1.5, .012), np.arange(-.3, .3, .012)), -1).reshape(-1, 2); on = np.abs(gx - [1., 0]).max(1) < .15; rs = np.random.default_rng(0); r_ = []
for k in range(120):
  up = 40 <= k < 80; hm.write(np.c_[gx, np.where(on & up, H0, 0) + rs.normal(0, .007, len(gx))], False, cam_xy=np.array([.12, 0])); r_.append(hm.under(np.array([[1.0, 0, 0]]))[0])
print("block appears: seen after", next(k for k in range(40, 80) if r_[k] > .05) - 39, "images | goes away: forgotten after", next(k for k in range(80, 120) if r_[k] < .015) - 79)
