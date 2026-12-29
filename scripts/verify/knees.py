"""knees.py <log.bin> <label>: load of the knees on the robot, from the motor currents: highest torque of each step (median and maximum) and time at the drive's limit.
One peak ampere = 210 x 0.424 / sqrt(2) = 62.96 N.m on the joint, friction included (about 5 N.m + 15 % of the load); the drive stops at 2.03 A = 128 N.m, 1.03 A = 65 N.m for ever."""
import sys

import mc_log_ui
import numpy as np

K, LIMIT = 62.96, 2.03
log, label = mc_log_ui.read_log(sys.argv[1]), sys.argv[2]
t = np.asarray(log["t"], float)
dt = float(np.median(np.diff(t)))
get = lambda key: np.nan_to_num(np.asarray(log[key], float))
cur = {s: np.abs(get(f"current_{s}_KNEE_P")) for s in "LR"}
if max(c.max() for c in cur.values()) == 0:
  sys.exit(print(f"KNEES {label}: no motor current in this log"))
cmd = np.stack([get(f"NewRLQPController_velCmd_{a}") for a in "xyz"], 1)
n = int(1 / dt)
steady = np.ones(len(t), bool)
steady[n:] = np.abs(cmd[n:] - cmd[:-n]).max(1) < 0.06
walk = steady & (np.linalg.norm(cmd, axis=1) > 0.08)
fz = np.abs(get("RightFootForceSensor_fz"))
w = max(1, int(0.03 / dt))
fz = np.convolve(fz, np.ones(w) / w, "same")
up = fz > 0.5 * np.percentile(fz[walk], 90) if walk.any() else fz > 1e9
turn = np.flatnonzero(np.diff(up.astype(int))) + 1
edges = np.flatnonzero(np.diff(np.r_[0, walk.astype(int), 0]))
for i, j in zip(edges[::2], edges[1::2]):
  if (j - i) * dt < 4:
    continue
  text = []
  for s in "LR":
    c = np.convolve(cur[s], np.ones(w) / w, "same")
    peaks = [K * c[k : k + int(0.8 / dt)].max() for k in turn if i <= k < j and up[k] == (s == "R")]
    if peaks:
      text.append(f"{s} step {np.median(peaks):3.0f} highest {max(peaks):3.0f} N.m, {1000 * dt * (cur[s][i:j] > 0.98 * LIMIT).sum():.0f} ms at the limit")
  print(f"KNEES {label} {t[i]:.0f}-{t[j - 1]:.0f} s command {' '.join(f'{x:+.2f}' for x in np.median(cmd[i:j], 0))} | " + " | ".join(text))
