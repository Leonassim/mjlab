"""quality_sum.py <label> <h>:<log> ...: deployment quality over a bench's mc_mujoco stairs runs, one QUALITY line.

Runs q_audit.py and mcm_stairs_steps.py on every log and aggregates (median over runs unless said):
  alt     swing target alternation rms, deg (q_audit)
  land90  landing peak Fz/BW p90
  sat     % of walk with a joint torque >= 97 % of its limit (sum over joints)
  flat95  loaded sole tilt p95, deg (max of pitch, roll)
  inpl    in-place steps per run (mean)
  pre     landings before the first tread
  margin  toe-to-riser margin, cm (median of run medians; min over runs as marginmin)
  over    descent sole past the nosing, median cm
  yaw     |pelvis yaw| at the last platform landing, deg
"""

import re
import subprocess
import sys

import numpy as np

S = "/home/lmoussafir/mjlab-rhps1/scripts/stairs"
PY = "/home/lmoussafir/mjlab-rhps1/.venv/bin/python"
lab = sys.argv[1]
num = r"(-?[\d.]+|nan)"
acc: dict[str, list] = {k: [] for k in ("alt", "land90", "sat", "flat95", "inpl", "pre", "margin", "marginmin", "over", "yaw")}
for arg in sys.argv[2:]:
  h, log = arg.split(":", 1)
  qa = subprocess.run([PY, f"{S}/q_audit.py", log, "x"], capture_output=True, text=True).stdout
  st = subprocess.run([PY, f"{S}/mcm_stairs_steps.py", log, h, "x"], capture_output=True, text=True).stdout
  m = re.search(r"alternation rms " + num, qa)
  m and acc["alt"].append(float(m.group(1)))
  m = re.search(r"peak Fz/BW median [\d.]+ p90 " + num, qa)
  m and acc["land90"].append(float(m.group(1)))
  m = re.search(r"torque >= 97 % limit \(% of walk\): (.*?) \|", qa)
  if m:
    acc["sat"].append(sum(float(v) for v in re.findall(r"[A-Z_]+ ([\d.]+)", m.group(1))))
  m = re.search(r"\|pitch\| p50 [\d.]+ p95 " + num + r", \|roll\| p50 [\d.]+ p95 " + num, qa)
  m and acc["flat95"].append(max(float(m.group(1)), float(m.group(2))))
  m = re.search(r"in-place (\d+)", st)
  m and acc["inpl"].append(int(m.group(1)))
  m = re.search(r"before the first tread: (\d+) landings", st)
  m and acc["pre"].append(int(m.group(1)))
  m = re.search(r"riser margin median " + num + " min " + num, st)
  if m and m.group(1) != "nan":
    acc["margin"].append(float(m.group(1))); acc["marginmin"].append(float(m.group(2)))
  m = re.search(r"descent: \d+ landings on steps, sole past an edge median " + num, st)
  m and acc["over"].append(float(m.group(1)))
  m = re.search(r"top yaw " + num, st)
  m and acc["yaw"].append(abs(float(m.group(1))))
f = lambda k, fn=np.median: f"{fn(acc[k]):.2f}" if acc[k] else "-"
print(f"QUALITY {lab}: alt {f('alt')} land90 {f('land90')} sat {f('sat')} flat95 {f('flat95')} inpl {f('inpl', np.mean)} "
      f"pre {f('pre')} margin {f('margin')} marginmin {f('marginmin', np.min)} over {f('over')} yaw {f('yaw')} "
      f"(runs {len(sys.argv) - 2})")
