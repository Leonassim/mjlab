"""walk_table.py <run> [--best N --lift CM]: compact table of the run's walkbench lines, or its N best checkpoints."""
import argparse, pathlib, re
p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--best", type=int, default=0); p.add_argument("--lift", type=float, default=0)
a = p.parse_args(); here = pathlib.Path(__file__).parent
s = (here / "walk_verdict.py").read_text(); g = {}; exec(s[:s.index("rows = [l for l")], g)
rows = {}
for l in (here.parents[1] / "logs/stairs_runs/walk.txt").read_text().splitlines():
  m = re.match(rf"WALK ({re.escape(a.run)}_\d+):", l)
  if m:
    f = lambda r: [float(x) for x in re.search(r, l).groups()] if re.search(r, l) else [float("nan")] * 2
    h = lambda k: sum(x * x for x in f(rf"{k} [\d.]+/([\d.]+)/([\d.]+)")) ** .5
    rows[m[1]] = ("fall none" in l, [x for x in g["judge"](l) if x != "nowalk"], f(r"lift med ([\d.]+) p10 ([\d.]+)"),
                  h("walk roll"), h("pitch"), h("yaw"), f(r"swing ([\d.]+) ")[0])
if a.best:
  ok = [(len(v[1]), -v[2][0], c) for c, v in rows.items() if v[0] and v[2][0] >= a.lift]
  print(*[c for *_, c in sorted(ok)[:a.best]])
else:
  for c, (ok, bad, lift, ro, pi, ya, vib) in rows.items():
    print(f"{c}: {'ok' if ok else 'FALL'} {11 - len(bad)}/11 {bad} lift {lift[0]}/{lift[1]} roll {ro:.1f} pitch {pi:.1f} yaw {ya:.1f} vib {vib}")
