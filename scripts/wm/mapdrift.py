"""mapdrift.py <mapfuse args>: where each single image puts the block in the odometry frame, by distance left: the drift between the good far view and the step"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapfuse.py")).read().split("def near(xy)")[0]; exec(src)
u0 = np.array([C, S]); v0 = np.array([-S, C]); rows = []
gx = np.arange(-.09, .0901, .01)
for (t, c, _, pel), l in list(zip(F, lev))[::2]:
  q = l[:, :2] - [X, Y]; a, b = q @ u0, q @ v0; up = (l[:, 2] > .028) & (l[:, 2] < .10); fl = np.abs(l[:, 2]) < .015; k = (np.abs(a) < .4) & (np.abs(b) < .4)
  if (up & k).sum() < 60: continue
  A1, B1, A0, B0 = a[up & k], b[up & k], a[fl & k], b[fl & k]; best = (-1e9, 0, 0)
  for dx in gx:
    for dy in gx:
      s = ((np.abs(A1 - dx) < .2) & (np.abs(B1 - dy) < .2)).sum() - ((np.abs(A1 - dx) > .2) | (np.abs(B1 - dy) > .2)).sum() - 1.5 * ((np.abs(A0 - dx) < .2) & (np.abs(B0 - dy) < .2)).sum()
      if s > best[0]: best = (s, dx, dy)
  d = .2 - max(abs((pel[:2] - [X, Y]) @ u0), abs((pel[:2] - [X, Y]) @ v0)); rows.append((-d, best[1], best[2], t))
r = np.array(rows)
for a, b in ((.9, 2), (.7, .9), (.55, .7), (.45, .55), (.35, .45), (.25, .35), (-.1, .25)):
  k = (r[:, 0] > a) & (r[:, 0] <= b)
  if k.sum() > 1: print(f"  edge at {a:.2f}-{b:.2f} m: {k.sum():3d} images, {r[k,3].min():.0f}-{r[k,3].max():.0f} s | block along {100*np.median(r[k,1]):+.1f} (sd {100*r[k,1].std():.1f}) across {100*np.median(r[k,2]):+.1f} (sd {100*r[k,2].std():.1f}) cm")
