"""transition.py <walk_metrics log .bin> [label]: standing -> walking, from the command to the first real lift-off (both feet down).

  load     share of the weight on the future stance foot: reversals > 10 % (hesitations), false unloads (< 30 N, then back)
  feet     worst travel, pivot and tilt of a loaded sole since the command
  pelvis   peak angular speed and acceleration, lateral travel / net lateral displacement (1 = straight shift)
  target   fastest 20 ms of the leg targets; rest = the same peaks over the 1.5 s before the command
"""
import sys
from pathlib import Path
src = (Path(__file__).parent / "walk_metrics.py").read_text()
exec(compile(src[:src.index("\ndef bands(")], "walk_metrics", "exec"))
gz = np.array([fp[pre, j, 2].mean() for j in range(2)])
sole = fp + np.einsum("ijkl,l->ijk", fR, np.array([0, 0, -1.0])) * gz[None, :, None]
fyaw = np.unwrap(np.degrees(np.arctan2(fR[:, :, 1, 0], fR[:, :, 0, 0])), axis=0, period=360)
kz = max(1, int(.02 * fs)); sm = lambda x: np.convolve(x, np.ones(kz) / kz, "same")
W = sm(np.linalg.norm(w, axis=1)); v = np.stack([sm(np.gradient(pos[:, i], dt)) for i in range(3)], 1)
acc = np.r_[np.zeros(kz), np.linalg.norm(v[kz:] - v[:-kz], axis=1) / .02]
dq = np.r_[np.zeros(kz), np.degrees(np.abs(qt[kz:, LEGS] - qt[:-kz, LEGS])).max(1)]
def rev(x, th):  # direction changes of at least th
  n_, lo, hi, d = 0, x[0], x[0], 0
  for y in x:
    lo, hi = min(lo, y), max(hi, y)
    if d >= 0 and hi - y > th: n_ += d > 0; d = -1; lo = hi = y
    elif d <= 0 and y - lo > th: n_ += d < 0; d = 1; lo = hi = y
  return n_
for a, b in segs(mv):
  c = vc[min(a + int(.5 * fs), b - 1)]; k = int(np.argmax(np.abs(c))); e = min(b, a + int(3 * fs))
  ls = sorted((x + a, y + a, j) for j in range(2) for x, y in segs(F[a:e, j] < 30))
  real = [l for l in ls if fp[l[0]:l[1], l[2], 2].max() - fp[l[0], l[2], 2] >= .01]
  if not real: print(f"TRANS {lab} {'xyz'[k]}{c[k]:+.2f}: no lift-off in 3 s"); continue
  f, _, sw = real[0]; st = 1 - sw
  share = sm(F[:, st] / np.maximum(F.sum(1), 1))[a:f]
  tr, pv, tl = [], [], []
  for j in range(2):
    ld = np.where(F[a:f, j] > .3 * BW)[0] + a
    tr.append(100 * np.linalg.norm(sole[ld, j, :2] - sole[a, j, :2], axis=1).max()); pv.append(np.abs(fyaw[ld, j] - fyaw[a, j]).max())
    tl.append(np.degrees(np.arccos(np.clip(fR[ld, j][:, :, 2] @ fR[a, j][:, 2], -1, 1))).max())
  y0 = np.arctan2(R[a, 1, 0], R[a, 0, 0]); lat = (pos[a:f, :2] - pos[a, :2]) @ [-np.sin(y0), np.cos(y0)]
  r = slice(max(0, a - int(1.5 * fs)), a)
  print(f"TRANS {lab} {'xyz'[k]}{c[k]:+.2f}: {(f - a) * dt:.2f}s | load {100 * share[0]:.0f}->{100 * share.max():.0f}% reversals {rev(share, .1)}"
        f" false unloads {sum(l[0] < f for l in ls if l is not real[0])} | feet travel {max(tr):.1f} cm pivot {max(pv):.1f} tilt {max(tl):.1f} deg"
        f" | pelvis {W[a:f].max():.0f} deg/s (rest {W[r].max():.0f}) acc {acc[a:f].max():.1f} (rest {acc[r].max():.1f}) m/s2"
        f" lat {100 * np.ptp(lat):.1f} cm path x{np.abs(np.diff(lat)).sum() / max(abs(lat[-1]), .005):.1f} | target {dq[a:f].max():.1f} (rest {dq[r].max():.1f}) deg/20ms")
