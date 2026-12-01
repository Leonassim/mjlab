"""verdict2.py <scorecard.txt> [out.md]: objectives of docs/coordination/plan.md per checkpoint, pair decisions.

Reads scorecard.sh lines (RELBENCH <run>_<it>_{com,hi,offp,offm}, QUALITY <run>_<it>, OMNI <run>_<it>).
Writes a markdown table and prints only new events (the bench loop wakes Claude on them):
  MILESTONE <run> 4cm|6cm   two consecutive checkpoints meet the climb thresholds
  REGRESS <run>             mean 4 cm score of the last 2 below the run's best 2 by >= 4 (of 36)
  PAIR <branch> vs <base>   both benched at >= 2 common iterations from the branch's first one: deltas
"""
import re
import sys
from collections import defaultdict

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "docs/coordination/verdicts2.md"
BASE = "tSc2"
PAIRS = {"tScJ2": BASE, "tScU": BASE, "tScP": BASE}
R = re.compile(r"RELBENCH (\S+?)_(\d+)_(com|hi|offp|offm): (?:SKIPPED [^,]+, )?no-fall (\d+)/(\d+), platform (\d+)/\d+, down (\d+)/\d+")
Q = re.compile(r"QUALITY (\S+?)_(\d+): (.*) \(runs")
O = re.compile(r"OMNI (\S+?)_(\d+): fall (\S+).*?\| (.*)")
d = defaultdict(lambda: defaultdict(dict))
for line in open(src):
  if m := R.search(line):
    run, it, k, nf, n, pf, dn = m.groups()
    d[run][int(it)][k] = (int(nf), int(pf), int(dn), int(n))
  elif m := Q.search(line):
    run, it, body = m.groups()
    d[run][int(it)]["q"] = {k: (None if v == "-" else float(v)) for k, v in re.findall(r"(\w+) (\S+)", body)}
  elif m := O.search(line):
    run, it, fall, body = m.groups()
    rat = [float(x) for x in re.findall(r"ratio (-?[\d.]+)", body)]
    st = re.search(r"stop drift ([\d.]+) cm, (\d+) landings", body)
    d[run][int(it)]["omni"] = (fall == "none", min(rat) if rat else 0.0, float(st.group(1)) if st else 99, int(st.group(2)) if st else 99)


def checks(c):
  """Objective -> (value text, pass) for one checkpoint."""
  r = {}
  if "com" in c:
    nf, pf, dn, n = c["com"]; r["4cm"] = (f"{nf}/{pf}/{dn}", nf >= 11 * n / 12 and pf >= 10 * n / 12 and dn >= 10 * n / 12)
  if "hi" in c:
    nf, pf, dn, n = c["hi"]; r["6cm"] = (f"{nf}/{pf}/{dn}", nf >= 5 * n / 6 and pf >= 5 * n / 6)
  if "offp" in c and "offm" in c:
    p = c["offp"][1] + c["offm"][1]; n = c["offp"][3] + c["offm"][3]; r["map±3"] = (f"{p}/{n}", p >= 0.75 * n)
  if "omni" in c:
    ok, mn, dr, ld = c["omni"]; r["omni"] = (f"{mn:.2f}/{dr:.0f}cm", ok and mn >= 0.6 and dr <= 3.0)
  q = c.get("q", {})
  lim = {"alt": ("<=", 0.15), "land90": ("<=", 2.0), "sat": ("<=", 5.0), "flat95": ("<=", 3.0), "inpl": ("<=", 1.0),
         "margin": (">=", 3.0), "over": ("<=", 3.0)}
  for k, (op, v) in lim.items():
    if q.get(k) is not None:
      r[k] = (f"{q[k]:g}", q[k] <= v if op == "<=" else q[k] >= v)
  return r


def score4(c):
  return sum(c["com"][:3]) * 12 / c["com"][3] if "com" in c else None


rows, ev = [], []
cols = ["4cm", "6cm", "map±3", "omni", "alt", "land90", "sat", "flat95", "inpl", "margin", "over"]
for run in sorted(d):
  its = sorted(d[run])
  ok4 = [i for i in its if checks(d[run][i]).get("4cm", ("", False))[1]]
  ok6 = [i for i in its if checks(d[run][i]).get("6cm", ("", False))[1]]
  for name, ok in (("4cm", ok4), ("6cm", ok6)):
    if any(a in ok and b in ok for a, b in zip(its, its[1:])):
      ev.append(f"MILESTONE {run} {name}")
  sc = [s for s in (score4(d[run][i]) for i in its) if s is not None]
  if len(sc) >= 4 and sum(sorted(sc)[-2:]) / 2 - sum(sc[-2:]) / 2 >= 4:
    ev.append(f"REGRESS {run}")
  for i in its:
    ch = checks(d[run][i])
    rows.append(f"| {run} | {i} | " + " | ".join(
      (f"{ch[k][0]} {'✓' if ch[k][1] else '✗'}" if k in ch else "-") for k in cols) + " |")
for br, base in PAIRS.items():
  if br not in d or base not in d:
    continue
  common = [i for i in sorted(d[br]) if i in d[base] and "com" in d[br][i] and "com" in d[base][i]]
  if len(common) >= 2:
    def mean(run, f):
      v = [f(d[run][i]) for i in common]; v = [x for x in v if x is not None]
      return sum(v) / len(v) if v else float("nan")
    dl = {"4cm": mean(br, score4) - mean(base, score4)}
    for k in ("alt", "inpl", "margin", "over", "land90"):
      dl[k] = mean(br, lambda c, k=k: c.get("q", {}).get(k)) - mean(base, lambda c, k=k: c.get("q", {}).get(k))
    ev.append(f"PAIR {br} vs {base} at {common}: " + ", ".join(f"{k} {v:+.2f}" for k, v in dl.items()))
old = set()
try:
  old = {l.strip() for l in open(out) if l.startswith(("MILESTONE", "REGRESS", "PAIR"))}
except FileNotFoundError:
  pass
with open(out, "w") as fo:
  fo.write("# Stairs scorecard verdicts (scripts/stairs/verdict2.py, plan: docs/coordination/plan.md)\n\n"
           "4cm/6cm = no-fall/platform/down; map±3 = platforms with the stairs declared 3 cm off; omni = min axis ratio / "
           "stop drift. ✓ = plan threshold met.\n\n| run | it | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2)
           + "\n" + "\n".join(rows) + "\n\n" + "\n".join(ev) + "\n")
for e in ev:
  if e not in old:
    print(e)
