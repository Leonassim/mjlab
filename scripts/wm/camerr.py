"""camerr.py <list.txt>: error of the height seen by the camera against the distance of a block, robot standing still. One line per recording: <capture prefix> <height of the block, cm, 0 = none> <distance from the toes, cm> [t0 t1].
Then the map kept by the two ways of merging images when the robot walks up to the block, with the errors just measured. Rule set beforehand (2026-12-28): --far-first stays only if its error is at most 0.6 cm when the foot is lifted."""
import sys, glob, os, collections, importlib.util, numpy as np
L = [l.split() for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]; sys.argv = sys.argv[:1]
sp = importlib.util.spec_from_file_location("rv", os.path.expanduser("~/src/rl_controller/scripts/vision/rhps1_vision.py")); rv = importlib.util.module_from_spec(sp); sp.loader.exec_module(rv)
cam = object.__new__(next(c for c in vars(rv).values() if isinstance(c, type) and hasattr(c, "frames"))); cam.edge = .05
cR, ct = rv.rpy_mat(1.48204, -.00503, -1.57088), np.array([.119, .0017, .1875]); R = .04; NX, NY = 50, 30  # 2 m ahead, 1.2 m wide, cells of 4 cm in the pelvis heading
def grow(m, n):
  for _ in range(n): q = np.pad(m, 1); m = q[1:-1, 1:-1] | q[2:, 1:-1] | q[:-2, 1:-1] | q[1:-1, 2:] | q[1:-1, :-2]
  return m
rows = []
for pre, H, D, *tt in L:
  H, D = float(H) / 100, float(D); t0, t1 = map(float, tt or (-1e9, 1e18)); E, Q = [], []
  for f in sorted(glob.glob(os.path.expanduser(pre) + "*.npz")):
    q = np.load(f); rays = (q["rays_x"], q["rays_y"])
    for k in np.where((q["t"] > t0) & (q["t"] < t1))[0][::2]:
      Rh, th = rv.pose_rt(q["head"][k]); Rp, tp = rv.pose_rt(q["pelvis"][k]); c = Rh @ ct + th; p = cam.points(q["depth"][k].copy(), rays, q["mask"])
      if len(p) < 300: continue
      p = p @ (Rh @ cR).T + c; h = Rp[:2, 0] / np.linalg.norm(Rp[:2, 0]); W = np.array([[h[0], h[1]], [-h[1], h[0]]]); Q.append((np.c_[(p[:, :2] - tp[:2]) @ W.T, p[:, 2]], W @ (c[:2] - tp[:2])))
  if not Q: print("no image:", pre); continue
  s = np.zeros(NX * NY); n = np.zeros(NX * NY); per = []
  for p, _ in Q:
    i = np.floor(p[:, :2] / R).astype(int) + [0, NY // 2]; ok = (i >= 0).all(1) & (i[:, 0] < NX) & (i[:, 1] < NY); j = i[ok, 0] * NY + i[ok, 1]; a = np.bincount(j, p[ok, 2], NX * NY); b = np.bincount(j, None, NX * NY); s += a; n += b; per.append(np.where(b > 1, a / np.maximum(b, 1), np.nan))
  z = np.where(n > 5, s / np.maximum(n, 1), np.nan); xy = (np.stack(np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij"), -1).reshape(-1, 2) + .5) * R - [0, NY // 2 * R]
  k = np.isfinite(z); w = k & (np.abs(z - np.nanpercentile(z, 30)) < .03)
  for _ in range(6): x = np.linalg.lstsq(np.c_[xy[w], np.ones(w.sum())], z[w], rcond=None)[0]; r = z - np.c_[xy, np.ones(len(xy))] @ x; w = k & (np.abs(r) < .012)
  slope = np.degrees(np.arctan(np.hypot(*x[:2]))); cx = np.median([c for _, c in Q], 0)
  if H == 0: print(f"{os.path.basename(pre):26s} no block: {len(Q)} images, floor tilted by {slope:.1f} deg, cells more than 1 cm off the floor {100 * (np.abs(r[k]) > .01).mean():.1f} %, worst {100 * np.nanmax(np.abs(r)):.1f} cm"); continue
  up = (r > H / 2).reshape(NX, NY); up = ~grow(~grow(up, 1), 1) & (up | ~k.reshape(NX, NY)); best = np.zeros_like(up); left = up.copy()
  while left.any():  # largest raised patch
    m = np.zeros_like(up); m.flat[np.flatnonzero(left)[0]] = True
    while True:
      g = grow(m, 1) & left
      if (g == m).all(): break
      m = g
    left &= ~m; best = m if m.sum() > best.sum() else best
  ins = ~grow(~best, 1)
  if ins.sum() < 6: print(f"{os.path.basename(pre):26s} block of {100 * H:.1f} cm at {D:.0f} cm: not found ({int(best.sum())} raised cells)"); continue
  I = ins.ravel() & k; FL = k & ~grow(best, 2).ravel() & grow(best, 9).ravel(); plane = np.c_[xy, np.ones(len(xy))] @ x; e = np.array([np.nanmedian(a[I]) - np.nanmedian((a - plane)[FL]) for a in per]) - np.median(plane[I]) - H
  P = np.vstack([a for a, _ in Q]); ij = np.floor(P[:, :2] / R).astype(int) + [0, NY // 2]; ok = (ij >= 0).all(1) & (ij[:, 0] < NX) & (ij[:, 1] < NY); P, ij = P[ok], ij[ok]; mid = np.flatnonzero(ins.any(0)); up_ = (P[:, 2] - np.c_[P[:, :2], np.ones(len(P))] @ x > H / 2) & grow(best, 1)[ij[:, 0], ij[:, 1]] & np.isin(ij[:, 1], mid)
  edge = np.median([np.percentile(P[up_ & (ij[:, 1] == j), 0], 1) for j in mid if (up_ & (ij[:, 1] == j)).sum() > 50]); rc = np.linalg.norm(xy[I].mean(0) - cx); rows.append((H, D, 100 * np.nanmedian(e), rc, 100 * edge))
  print(f"{os.path.basename(pre):26s} block of {100 * H:.1f} cm at {D:.0f} cm: {len(Q):3d} images, seen {100 * np.nanmedian(e):+.2f} cm off in height (one image +- {100 * np.nanstd(e):.2f}), its middle {100 * rc:.0f} cm from the camera, front edge {100 * edge:.0f} cm ahead of the pelvis, floor tilted by {slope:.1f} deg")
if len(rows) > 1:
  a = np.array(rows); off = np.median(a[:, 4] - a[:, 1]); print("\ndistance: front edge against the tape, mean offset removed:", " ".join(f"{D:.0f}:{x - D - off:+.1f}" for _, D, _, _, x in rows), "cm"); G = collections.defaultdict(list)
  for H, D, e, rc, _ in rows: G[H, D].append((e, rc))
  for H in sorted({r[0] for r in rows}):
    T = sorted((np.mean([v[1] for v in G[h, d]]), np.mean([v[0] for v in G[h, d]]), max(v[0] for v in G[h, d]) - min(v[0] for v in G[h, d]), d) for h, d in G if h == H); print(f"block of {100 * H:.1f} cm | " + " | ".join(f"{d:.0f} cm: {e:+.2f} (there and back differ by {s:.2f})" for _, e, s, d in T))
    if len(T) < 3: continue
    gx = np.stack(np.meshgrid(np.arange(-.2, 2.4, .02), np.arange(-.3, .3, .02)), -1).reshape(-1, 2); on = (np.abs(gx - [1.5, 0]) < .2).all(1); rs = np.random.default_rng(0)
    for nm, ff in (("half of each new image", False), ("--far-first", True)):
      hm = rv.HeightMap(far_first=ff); o = {}
      for px in np.arange(0, 1.02, .01):  # 0.15 m/s, 15 images per second; pelvis px, camera 0.15 ahead, floor seen from 0.25 m of the camera
        c = np.array([px + .15, 0]); r = np.linalg.norm(gx - c, axis=1); see = (gx[:, 0] > c[0] + .1) & (r < 1.9); hm.centre = np.array([px, 0]); hm.write(np.c_[gx, np.where(on, H + np.interp(r, [t[0] for t in T], [t[1] / 100 for t in T]), 0) + rs.normal(0, .007, len(gx))][see], False, cam_xy=c)
        for d in (.7, .45, .3):
          if abs(1.3 - px - d) < .006: o[d] = 100 * (np.median(hm.under(np.c_[gx[on], np.zeros(on.sum())])) - H)
      print(f"   walking up, {nm:22s}: " + ", ".join(f"edge {100 * d:.0f} cm from the pelvis {v:+.2f} cm" for d, v in o.items()) + ("" if not ff else "  -> " + ("KEPT" if abs(o[.3]) <= .6 else "DROPPED") + " (limit 0.6 cm)"))
