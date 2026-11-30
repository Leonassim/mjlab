"""verdict.py <benchloop.txt> [out.md]: automatic verdict per run from the mc_mujoco bench lines.

Reads RELBENCH lines (<tag>_<it>, _com = real CoM -1.2 cm, _hi = 5-6 cm) and STEPS lines, groups them by run tag,
and judges each run on its last 3 benched checkpoints:
  MILESTONE  real-CoM no-fall >= 11/12 and platform >= 10/12 on 2 consecutive checkpoints, and descent sole past
             edge median <= 3 cm (the 5-6 cm line is reported, the milestone is the robot-CoM 2-4 cm bench)
  PROGRESS   mean real-CoM score of the last 3 above the run's first 3 by >= 1.5 (no-fall + platform, of 24)
  STALL      neither, after >= 4 checkpoints
  REGRESS    last 3 below the first 3 by >= 3: candidate stop
Writes a markdown table (default docs/coordination/verdicts.md) and prints changed verdicts only.
"""
import re
import sys
from collections import defaultdict

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "docs/coordination/verdicts.md"
R = re.compile(r"RELBENCH (\S+?)_(\d+)(_com|_hi)?: (?:SKIPPED [^,]+, )?no-fall (\d+)/(\d+), platform (\d+)/(\d+)")
S = re.compile(r"STEPS (\S+?)_(\d+): before the first tread: (\d+) landings.*?(?:descent: \d+ landings on steps, sole past an edge median ([\d.]+) cm)?")
runs = defaultdict(lambda: defaultdict(dict))
for line in open(src):
  m = R.search(line)
  if m:
    tag, it, kind, nf, n, pf, _ = m.groups()
    runs[tag][int(it)][(kind or "_nom").lstrip("_")] = (int(nf), int(pf), int(n))
    continue
  m = S.search(line)
  if m:
    tag, it, pre, over = m.groups()
    d = re.search(r"descent: \d+ landings on steps, sole past an edge median ([\d.]+) cm", line)
    runs[tag][int(it)]["steps"] = (int(pre), float(d.group(1)) if d else None)
rows, verdicts = [], {}
for tag, cks in sorted(runs.items()):
  its = sorted(i for i in cks if "com" in cks[i] or "nom" in cks[i])
  if not its:
    continue
  sc = lambda i, k: (cks[i][k][0] + cks[i][k][1]) * 12 / cks[i][k][2] if k in cks[i] else None
  com = [(i, sc(i, "com")) for i in its if sc(i, "com") is not None]
  ok = [i for i in its if "com" in cks[i] and cks[i]["com"][0] >= 11 and cks[i]["com"][1] >= 10]
  cons = any(b == a2 for a, b in zip(its, its[1:]) for a2 in [a] if a in ok and b in ok) if len(ok) >= 2 else False
  cons = any(its[k] in ok and its[k + 1] in ok for k in range(len(its) - 1))
  last = its[-1]
  desc = cks[last].get("steps", (None, None))[1]
  v = "STALL" if len(its) >= 4 else "EARLY"
  if len(com) >= 4:
    first = sum(s for _, s in com[:3]) / 3
    lst = sum(s for _, s in com[-3:]) / 3
    if lst - first >= 1.5:
      v = "PROGRESS"
    elif first - lst >= 3:
      v = "REGRESS"
  if cons and (desc is None or desc <= 3.0):
    v = "MILESTONE"
  verdicts[tag] = v
  f = lambda k: "/".join(str(x) for x in cks[last][k][:2]) if k in cks[last] else "-"
  st = cks[last].get("steps")
  rows.append(f"| {tag} | {last} | {len(its)} | {f('nom')} | {f('com')} | {f("hi")} | "
              f"{st[0] if st else '-'} | {st[1] if st and st[1] is not None else '-'} | **{v}** |")
old = {}
try:
  for line in open(out):
    m = re.match(r"\| (\S+) \|.*\*\*(\w+)\*\* \|", line)
    if m:
      old[m.group(1)] = m.group(2)
except FileNotFoundError:
  pass
with open(out, "w") as fo:
  fo.write("# Stairs teacher verdicts (scripts/stairs/verdict.py, from the mc_mujoco bench loop)\n\n"
           "Scores no-fall/platform of 12 (5-6 cm: of 2). Real CoM = chest -3.7 cm. Steps = landings before the "
           "first tread; overhang = descent sole past the nosing, median cm.\n\n"
           "| run | last ckpt | benched | 2-4 cm | real CoM | 5-6 cm | steps | overhang | verdict |\n"
           "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
for tag, v in verdicts.items():
  if old.get(tag) != v:
    print(f"VERDICT {tag}: {old.get(tag, 'new')} -> {v}")
