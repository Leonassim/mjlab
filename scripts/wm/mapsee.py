"""mapsee.py <mapfuse args>: which part of the block and of the floor before it the camera really sees while the robot comes closer, and at which range"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapfuse.py")).read().split("def run(")[0]; exec(src)
B = sd > .035; age = np.full(N * N, np.nan); rows = []
u = C * (cc[:, 0] - X) + S * (cc[:, 1] - Y); v = -S * (cc[:, 0] - X) + C * (cc[:, 1] - Y); FL = (u < -.235) & (u > -.40) & (np.abs(v) < .2)
for (t, c, _, pel), p in zip(F, lev):
  i = (np.floor(p[:, :2] / R5) - o0).astype(int); ok = ((i >= 0) & (i < N)).all(1); s = i[ok, 0] * N + i[ok, 1]; n = np.bincount(s, None, N * N); hit = n > 2; age[hit] = t
  Rh, _ = rv.pose_rt(pel) if len(pel) == 7 else (np.eye(3), 0); r = np.linalg.norm(np.c_[cc[B] - c[:2], np.full(B.sum(), c[2] - np.median(p[:, 2]) - .9)], axis=1)
  zb = np.bincount(s, p[ok, 2], N * N)[B & hit] / n[B & hit]; rows.append((-near(pel[None, :2])[0], hit[B].mean(), np.nanmax(t - age[B]) if np.isfinite(age[B]).any() else np.nan, hit[FL].mean(), 100 * (np.median(zb) - H0) if len(zb) else np.nan))
r = np.array(rows)
for a, b in ((1.2, 2), (.9, 1.2), (.7, .9), (.55, .7), (.45, .55), (.35, .45), (.25, .35), (-.1, .25)):
  k = (r[:, 0] > a) & (r[:, 0] <= b)
  if k.sum() > 2: print(f"  edge at {a:.2f}-{b:.2f} m: {k.sum():3d} images | block cells seen now {100*r[k,1].mean():3.0f} % | oldest {np.nanmax(r[k,2]):.1f} s | floor just before it seen {100*r[k,3].mean():3.0f} % | block read alone {np.nanmedian(r[k,4]):+.1f} cm")
q = np.load(sorted(glob.glob(os.path.expanduser(A[0]) + "*.npz"))[0]); D = [np.degrees(np.arcsin(-np.clip((rv.pose_rt(q["pelvis"][k])[0].T @ rv.pose_rt(q["head"][k])[0])[2, 0], -1, 1))) for k in range(0, len(q["t"]), 10)]; print(f"  head pitch against the pelvis {np.median(D):.1f} deg")
