"""walk_verdict.py <walk.txt> <run>: criteria pass/fail per WALK line of <run>; prints a line (waking walkloop.sh)
when the newest checkpoint passes more criteria than every earlier one, or passes them all.
Thresholds: slot 18 in walkbench.sh (mc_mujoco, 2026-12-11: roll 4.2, pitch 2.7, yaw 4.5, step 3.0, lift 4.0/1.9,\nimpact 1.56, flat 2.6/1.0) and Léo's criteria."""

import re
import sys

LIM = {  # name: (regex on the WALK line, test, label)
  "fall": (r"fall (\S+)", lambda v: v == "none", "no fall"),
  "roll": (r"torso walk roll [\d.]+/([\d.]+)/([\d.]+)", lambda a, b: (float(a) ** 2 + float(b) ** 2) ** .5 <= 4.5,
           "roll 2-8 Hz <= 4.5 deg/s"),
  "pitch": (r"walk roll \S+ pitch [\d.]+/([\d.]+)/([\d.]+)", lambda a, b: (float(a) ** 2 + float(b) ** 2) ** .5 <= 3.0,
            "pitch 2-8 Hz <= 3 deg/s"),
  "yaw": (r"yaw [\d.]+/([\d.]+)/([\d.]+)", lambda a, b: (float(a) ** 2 + float(b) ** 2) ** .5 <= 6.0,
          "yaw 2-8 Hz <= 6 deg/s"),
  "jerk": (r"legstep p99 ([\d.]+)deg", lambda v: float(v) <= 3.2, "leg target step p99 <= 3.2 deg/20 ms"),
  "legvib": (r"legvib 4-12Hz swing ([\d.]+)", lambda v: float(v) <= 4.5, "swing-leg target speed 4-12 Hz <= 4.5 deg/s"),
  "lift": (r"lift med ([\d.]+) p10 ([\d.]+)cm", lambda m, p: float(m) >= 4.0 and float(p) >= 2.0,
           "lift median >= 4 cm, p10 >= 2"),
  "impact": (r"Fz/BW p90 ([\d.]+)", lambda v: float(v) <= 1.6, "landing Fz p90 <= 1.6 BW"),
  "flat": (r"flat roll p95 ([\d.]+) pitch p95 ([\d.]+)", lambda r, p: float(r) <= 3.0 and float(p) <= 3.0,
           "loaded sole roll/pitch p95 <= 3 deg"),
  "track": (r"track (.*?) \|", lambda v: all(abs(float(r)) >= {"x": .6, "y": .3, "z": .5}[a[0]]
                                               and float(r) > 0 for a, r in (x.split(":") for x in v.split())
                                               if not (a[0] == "x" and abs(float(a[1:])) > 0.2)),
            "speed ratio x >= 0.6, y >= 0.3, yaw >= 0.5 (x 0.3 is above the walker's VMAX 0.15: not judged)"),
  "stop": (r"stop drift ([\d.]+)cm", lambda v: float(v) <= 2.0, "stop drift <= 2 cm"),
}


def judge(line):
  m = re.search(r"lift med \S+ p10 \S+cm n(\d+)", line)
  if not m or int(m.group(1)) < 20:  # standing or shuffling: dynamics are trivially calm, never a BEST
    return ["nowalk"] + list(LIM)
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
