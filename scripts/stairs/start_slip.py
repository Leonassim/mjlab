"""start_slip.py <walk_metrics log .bin> [label]: foot slip and start of motion of one walkbench run (KEEP_LOGS).

  slip   per stance (Fz > 30 % BW, 40 ms trimmed at both ends): horizontal travel and yaw pivot of the sole point, median / p90
  start  per departure from rest, until the second foot has landed (2.5 s max): delay to the first lift-off, peak pelvis tilt
         and angular speed, false lifts (a foot unloaded but under 1 cm), travel against the command
  first  same window: stance-foot slip and pivot, landing force, pelvis acceleration, leg target speed, first lift height
  ref    same tilt and angular speed peaks over the steady walk of the same segment (windows of the same length)
"""
import re, sys
from pathlib import Path
src = (Path(__file__).parent / "walk_metrics.py").read_text()
exec(compile(src[:src.index("\ndef bands(")], "walk_metrics", "exec"))
gz = np.array([fp[pre, j, 2].mean() for j in range(2)])
sole = fp + np.einsum("ijkl,l->ijk", fR, np.array([0, 0, -1.0])) * gz[None, :, None]
fyaw = np.unwrap(np.degrees(np.arctan2(fR[:, :, 1, 0], fR[:, :, 0, 0])), axis=0, period=360)
tr = int(.04 * fs); sl, pv = [], []
for j in range(2):
  for a, b in segs((F[:, j] > .3 * BW) & ok & mv):
    if b - a > 2 * tr + .1 * fs:
      s = sole[a + tr:b - tr, j, :2]
      sl.append(100 * np.linalg.norm(s - s[0], axis=1).max()); pv.append(np.ptp(fyaw[a + tr:b - tr, j]))
W = np.linalg.norm(w, axis=1)
vs = np.gradient(pos, dt, axis=0); km = max(1, int(.02 * fs)); vs = np.stack([np.convolve(vs[:, i], np.ones(km) / km, "same") for i in range(3)], 1)
kk = max(1, int(.03 * fs)); W = np.convolve(W, np.ones(kk) / kk, "same")
q = lambda x, p: np.quantile(x, p) if len(x) else np.nan
print(f"SLIP {lab}: {q(sl, .5):.1f}/{q(sl, .9):.1f} cm, pivot {q(pv, .5):.1f}/{q(pv, .9):.1f} deg, n{len(sl)} (med/p90)")
for a, b in segs(mv):
  c = vc[min(a + int(.5 * fs), b - 1)]; k = int(np.argmax(np.abs(c))); e = min(b, a + int(2.5 * fs))
  ls = sorted((x + a, y + a, j) for j in range(2) for x, y in segs(F[a:e, j] < 30))
  h = [100 * (fp[x:y, j, 2].max() - fp[x, j, 2]) for x, y, j in ls]
  real = [l for l, z_ in zip(ls, h) if z_ >= 1]
  second = next((l for l in real if l[2] != real[0][2]), None) if real else None
  f = second[1] if second else e
  ref = [(tilt[i:i + f - a].max(), W[i:i + f - a].max()) for i in range(e, b - (f - a), max(1, int(.25 * fs)))]
  rt, rw = (np.median([r[0] for r in ref]), np.median([r[1] for r in ref])) if ref else (np.nan, np.nan)
  s = np.sign(c[k]); y0 = yaw0 = np.arctan2(R[a, 1, 0], R[a, 0, 0])
  d = pos[a:f, :2] - pos[a, :2]
  dev = np.degrees(np.arccos(np.clip(R[a:f, 2] @ R[a, 2], -1, 1))).max()  # pelvis lean change since the rest
  al = [d @ [np.cos(y0), np.sin(y0)], d @ [-np.sin(y0), np.cos(y0)]][k] * s if k < 2 else np.zeros(1)
  # First step: the stance foot's travel and pivot under load, both landings, the fastest 20 ms of the leg targets and of the
  # pelvis velocity, against the steady walk of the same segment (q90 of windows of the same length).
  st = [(100 * np.linalg.norm(sole[x + tr:y - tr, j, :2] - sole[x + tr, j, :2], axis=1).max(), np.ptp(fyaw[x + tr:y - tr, j]))
        for j in range(2) for x, y in segs(F[a:f, j] > .3 * BW) for x, y in [(x + a, y + a)] if y - x > 2 * tr + .1 * fs]
  ld = [F[l[1]:l[1] + int(.15 * fs), l[2]].max() / BW for l in ls if l[1] < e]
  kz = max(1, int(.02 * fs)); dv = np.linalg.norm(vs[kz:] - vs[:-kz], axis=1) / .02; dq = np.degrees(np.abs(qt[kz:, LEGS] - qt[:-kz, LEGS])).max(1)
  pk = lambda z_: (z_[a:f].max(), np.quantile([z_[i:i + f - a].max() for i in range(e, max(e + 1, b - (f - a)), max(1, int(.25 * fs)))], .9))
  (ac, ac0), (tg, tg0) = pk(dv), pk(dq)
  print(f"FIRST {lab} {'xyz'[k]}{c[k]:+.2f}: slip {max([x[0] for x in st], default=np.nan):.1f} cm pivot {max([x[1] for x in st], default=np.nan):.1f} deg"
        f" | landing {max(ld, default=np.nan):.2f} BW | pelvis acc {ac:.1f} (walk {ac0:.1f}) m/s2 | leg target {tg:.1f} (walk {tg0:.1f}) deg/20ms"
        f" | first lift {h[ls.index(real[0])] if real else np.nan:.1f} cm")
  print(f"START {lab} {'xyz'[k]}{c[k]:+.2f}: lift-off {(real[0][0] - a) * dt if real else np.nan:.2f}s"
        f" | tilt {tilt[a:f].max():.1f} (rest {tilt[a]:.1f}, walk {rt:.1f}) deg, change {dev:.1f} | ang speed {W[a:f].max():.0f} (walk {rw:.0f}) deg/s"
        f" | false lifts {sum(z_ < 1 for z_ in h)} | backward travel {-100 * min(0, al.min()):.1f} cm")
