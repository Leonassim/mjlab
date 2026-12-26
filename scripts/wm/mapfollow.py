"""mapfollow.py <mapfuse args>: does the map still sit on the block when the odometry drifts at the step? Cells that differ by more than 3.5 cm from what the last image shows (block for floor or floor for block)"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapfuse.py")).read().split("# square:")[0]; exec(src)
H = {n: rv.HeightMap(far_first=f) for n, f in (("old", False), ("far", True))}; R = {n: [] for n in H}; ed = []
for (t, c, p, pel), l in zip(F, lev):
  z0 = np.median((p[:, 2] - l[:, 2])); q = np.c_[l[:, :2], l[:, 2] + z0]; i = np.floor(q[:, :2] / R5).astype(int); _, inv = np.unique(i, axis=0, return_inverse=True); inv = inv.ravel(); n = np.bincount(inv); m = np.bincount(inv, l[:, 2]) / n; s2 = np.bincount(inv, (l[:, 2] - m[inv]) ** 2) / n
  ok = (n > 3) & (s2 < .008 ** 2) & (np.abs(m) < .10); xy = np.stack([np.bincount(inv, q[:, k]) / n for k in (0, 1)], 1)[ok]; m = m[ok]; near_ = np.linalg.norm(xy - pel[:2], axis=1) < 1.; up = m > .035; 
  for k, h in H.items():
    h.centre = pel[:2]; h.write(p, False, cam_xy=c[:2]); _, _, sl, key = h._slots(np.c_[xy, m]); kn = h.key[sl] == key; e = h.h[sl] - np.median(h.h[sl][kn & (np.abs(m) < .015)]) - m if (kn & (np.abs(m) < .015)).sum() > 5 else np.full(len(m), np.nan)
    b = near_ & kn & np.isfinite(e); R[k].append((t, (np.abs(e[b]) > .035).sum(), (np.abs(e[b]) > .035)[up[b]].sum(), b.sum()))
for k in H:
  r = np.array(R[k]); T0 = r[-1, 0]; print(f"  {k}: " + " | ".join(f"{a:.0f}-{b:.0f} s before the end: {r[w,1].mean():.1f} cells wrong of {r[w,3].mean():.0f} (worst {r[w,1].max():.0f})" for a, b in ((30, 8), (8, 4), (4, 0)) for w in [(r[:, 0] >= T0 - a) & (r[:, 0] <= T0 - b)] if w.sum() > 2))
