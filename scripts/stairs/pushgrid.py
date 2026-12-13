"""pushgrid.py: falls per 100 pushes for each policy of logs/stairs_runs/pushgrid.txt, 95 % interval, fatal push directions (0 = forward, 90 = left).

Pushes are timed from the simulation start, the fall of walk_metrics.py from the arming (4.7 s); the command sequence ends at 68 s.
"""
import collections, pathlib, re
from scipy.stats import chi2
ARM, END = 4.675, 68.0
d = collections.OrderedDict()
for l in (pathlib.Path(__file__).parents[2] / "logs/stairs_runs/pushgrid.txt").read_text().splitlines():
  m = re.match(r"WALK (\S+@[\d.]+)~([\d.]+)~([\d.]+): fall (\S+)", l)
  if m:
    t0, p, t = float(m[2]), float(m[3]), None if m[4] == "none" else float(m[4].rstrip("s")) + ARM
    d.setdefault(m[1], []).append((int(((t or END) - t0) // p) + 1, t))
for k, v in d.items():
  n, f = sum(a for a, _ in v), [(a - 1) * 135 % 360 for a, t in v if t]
  lo, hi = (chi2.ppf(.025, 2 * len(f)) / 2 if f else 0), chi2.ppf(.975, 2 * len(f) + 2) / 2
  print(f"{k:22s} falls {len(f)}/{len(v)}  {100 * len(f) / n:5.1f} per 100 pushes [{100 * lo / n:.1f}-{100 * hi / n:.1f}] ({n})  fatal directions {f}")
