"""mapangle.py <capture prefix> <t0> <t1>: height of the real block (6.5 cm) read from the angles of its two front edges, not from the distance the camera measures.
Each image is compared with drawn blocks (distance x, height h); the mean depth error of the floor and of the top is free, so only the place of the edges in the image speaks.
Same principle as an edge seen in colour, at the resolution of the depth image (0.23 deg a pixel): tells whether a colour camera is worth adding.
2026-12-26, three captures: 6.6 +- 0.5 cm and 7.2 +- 0.4 cm at 0.7-0.9 m, but 7.4 to 10 cm (limit of the search) under 0.7 m: not usable, the front face is only 3 to 5 pixels high there and the corner with the floor
is rounded. The distance reads 6.6 to 6.8 cm at 0.7-0.9 m and 5.8 to 5.9 under 0.5 m: a reading taken from far and kept is better than any reading of the depth camera from near."""
import sys, os, numpy as np
A = sys.argv[1:]; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapfuse.py")).read().split("def near(xy)")[0]; sys.argv = ["mapfuse.py", *A]; exec(src)
def tilt(c, p):
  z0 = np.percentile(p[:, 2], 25); w = np.abs(p[:, 2] - z0) < .03; o = p[:, :2] - c[:2]; pr = np.diag([1 / np.radians(.7) ** 2] * 2 + [0]) * .006 ** 2
  for _ in range(4):
    M = np.c_[o[w], np.ones(w.sum())]; s = min(1, 400 / w.sum()); x = np.linalg.solve(M.T @ M * s + pr, M.T @ p[w, 2] * s); r = p[:, 2] - np.c_[o, np.ones(len(o))] @ x; w = np.abs(r) < .015
  return np.c_[p[:, :2], r], c[2] - x[2]
hs = np.arange(.03, .1001, .0025); xs = np.arange(-.05, .0501, .005); R = []
for t, c, p, pel in F[::2]:
  q, Hc = tilt(c, p); rot = lambda a: np.c_[C * (a[:, 0] - X) + S * (a[:, 1] - Y), -S * (a[:, 0] - X) + C * (a[:, 1] - Y)]
  uv, cu = rot(q), rot(c[None, :2])[0]; k = int(np.argmax(np.abs(cu))); sg = -np.sign(cu[k]); u, v, uc, vc = sg * uv[:, k], uv[:, 1 - k], sg * cu[k], cu[1 - k]
  ok = (np.abs(v) < .15) & (u > -.45) & (u < .10) & (q[:, 2] > -.04) & (q[:, 2] < .12)
  if ok.sum() < 150 or uc > -.25: continue
  d = np.c_[u - uc, v - vc, q[:, 2] - Hc][ok]; rho = np.linalg.norm(d, axis=1); d /= rho[:, None]; du, dz = d[:, 0], d[:, 2]; tf = Hc / -dz; best = (1e9,); J = np.zeros((len(xs), len(hs)))
  for i, dx in enumerate(xs):
    x0 = -.2 + dx; tw = (x0 - uc) / du; zw = Hc + tw * dz
    for j, h in enumerate(hs):
      wall = (zw >= 0) & (zw <= h); top = zw > h; r = rho - np.where(wall, tw, np.where(top, (Hc - h) / -dz, tf)); fl = ~wall & ~top
      if top.sum() < 20 or fl.sum() < 20: J[i, j] = np.nan; continue
      bf = np.median(r[fl]); r = r - np.where(top, np.median(r[top]), bf); J[i, j] = np.minimum(np.abs(r), .02).mean()
  if np.isnan(J).all(): continue
  i, j = np.unravel_index(np.nanargmin(J), J.shape); jj = J[i]; h = hs[j]
  if 0 < j < len(hs) - 1 and np.isfinite(jj[j - 1:j + 2]).all(): h += .0025 * .5 * (jj[j - 1] - jj[j + 1]) / max(1e-9, jj[j - 1] - 2 * jj[j] + jj[j + 1])
  z = q[ok, 2][(u[ok] > -.2 + xs[i] + .05)]; R.append((-.2 + xs[i] - uc, h, np.median(z), xs[i], np.nanmin(J), J.shape[1] - 1 == j or j == 0))
R = np.array(R); print(f"camera height {Hc:.2f} m, {len(R)} images")
for a, b in ((.25, .5), (.5, .7), (.7, .9), (.9, 1.2), (1.2, 1.6)):
  k = (R[:, 0] > a) & (R[:, 0] < b)
  if k.sum() > 3: r = R[k]; print(f"front edge {a:.2f}-{b:.2f} m ahead of the camera, {k.sum():3d} im: height by distance {100*np.median(r[:,2]):.1f} +- {100*r[:,2].std():.1f} cm | by angles {100*np.median(r[:,1]):.1f} +- {100*r[:,1].std():.1f} cm, at the limit {100*r[:,5].mean():.0f} % | residual {1000*np.median(r[:,4]):.1f} mm")
