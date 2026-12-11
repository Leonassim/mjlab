"""walk_verdict.py <walk.txt> <run>: criteria pass/fail per WALK line of <run>; prints a line (waking walkloop.sh)
when the newest checkpoint passes more criteria than every earlier one, or passes them all.
Thresholds: slot 18 in walkbench.sh (mc_mujoco, 2026-12-11) and Léo's criteria."""

import re
import sys

LIM = {  # name: (regex on the WALK line, test, label)
  "fall": (r"fall (\S+)", lambda v: v == "none", "no fall"),
  "roll": (r"torso walk roll [\d.]+/([\d.]+)/([\d.]+)", lambda a, b: (float(a) ** 2 + float(b) ** 2) ** .5 <= 4.0,
           "roll 2-8 Hz <= 4 deg/s"),
  "pitch": (r"pitch [\d.]+/([\d.]+)/([\d.]+)", lambda a, b: (float(a) ** 2 + float(b) ** 2) ** .5 <= 3.5,
            "pitch 2-8 Hz <= 3.5 deg/s"),
  "jerk": (r"legstep p99 ([\d.]+)deg", lambda v: float(v) <= 3.2, "leg target step p99 <= 3.2 deg/20 ms"),
  "lift": (r"lift med ([\d.]+) p10 ([\d.]+)cm", lambda m, p: float(m) >= 4.0 and float(p) >= 2.5,
           "lift median >= 4 cm, p10 >= 2.5"),
  "impact": (r"Fz/BW p90 ([\d.]+)", lambda v: float(v) <= 1.6, "landing Fz p90 <= 1.6 BW"),
  "flat": (r"flat roll p95 ([\d.]+) pitch p95 ([\d.]+)", lambda r, p: float(r) <= 3.0 and float(p) <= 3.0,
           "loaded sole roll/pitch p95 <= 3 deg"),
  "stop": (r"stop drift ([\d.]+)cm", lambda v: float(v) <= 2.0, "stop drift <= 2 cm"),
}


def judge(line):
  fails = []
  for k, (rx, f, _) in LIM.items():
    m = re.search(rx, line)
    if not m or not f(*m.groups()):
      fails.append(k)
  return fails


rows = [l for l in open(sys.argv[1]) if l.startswith(f"WALK {sys.argv[2]}_")]
if rows:
  res = [(l.split()[1].rstrip(":"), judge(l)) for l in rows]
  name, fails = res[-1]
  best = min((len(f) for _, f in res[:-1]), default=len(LIM) + 1)
  if not fails or len(fails) < best:
    print(f"{'PASS' if not fails else 'BEST'} {name}: {len(LIM) - len(fails)}/{len(LIM)}"
          + (f", fails {' '.join(fails)}" if fails else ""))
