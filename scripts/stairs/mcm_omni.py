"""mcm_omni.py <mc_rtc .bin> [label]: flat omni + stop bench of one mc_mujoco run (RLQP_BENCH_VEL_SEQ).

Segments = runs of constant velCmd. Per moving segment (first 1 s dropped): speed along the commanded axis in the
pelvis heading frame / oseq_eval's targets (fwd 0.12, back/side 0.08 m/s, yaw 0.3 rad/s). Final zero segment
(stop): pelvis drift over its last 3 s and the landings in it. Falls: pelvis z < 0.55.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

_READ = """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
keep = ("FloatingBase_position_", "FloatingBase_orientation_", "NewRLQPController_velCmd_", "LeftFootForceSensor_fz",
        "RightFootForceSensor_fz")
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == "t" or k.startswith(keep)})
"""
TGT = {"vx+": 0.12, "vx-": 0.08, "vy": 0.08, "wz": 0.3}
log = sys.argv[1]
lab = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(log)
with tempfile.TemporaryDirectory() as d:
  out = os.path.join(d, "l.npz")
  subprocess.run(["/usr/bin/python3", "-c", _READ, log, out], check=True, stderr=subprocess.DEVNULL)
  z = dict(np.load(out))
t = z["t"]; dt = float(np.median(np.diff(t)))
pos = np.stack([z[f"FloatingBase_position_{a}"] for a in "xyz"], 1)
w, x, y, zz = (z[f"FloatingBase_orientation_{a}"] for a in "wxyz")
yaw = np.unwrap(np.arctan2(2 * (w * -zz + -x * -y), 1 - 2 * (y * y + zz * zz)))  # logged quaternion is the inverse
vc = np.stack([z[f"NewRLQPController_velCmd_{a}"] for a in "xyz"], 1)
F = np.stack([z["LeftFootForceSensor_fz"], z["RightFootForceSensor_fz"]], 1)
fall = np.where(pos[:, 2] < 0.55)[0]
end = fall[0] if len(fall) else len(t)
on = np.where(np.abs(vc).sum(1) > 1e-3)[0]
if not len(on):
  sys.exit(f"{lab}: no command")
chg = np.where(np.abs(np.diff(vc, axis=0)).sum(1) > 1e-6)[0] + 1
bounds = [on[0]] + [c for c in chg if c > on[0]] + [len(t)]
res = []
for a, b in zip(bounds[:-1], bounds[1:]):
  c = vc[a]
  if a >= end:
    break
  if b > end:  # cut by the fall: no ratio
    res.append(f"fell during {'vx vy wz'.split()[int(np.argmax(np.abs(c)))]}{'+' if c[np.argmax(np.abs(c))] > 0 else '-'}")
    break
  if b - a < int(1.5 / dt):
    continue
  if np.abs(c).sum() < 1e-6:  # stop
    s = max(a, b - int(3.0 / dt))
    land = int(sum(((F[s + 1:b, f] > 30) & (F[s:b - 1, f] <= 30)).sum() for f in range(2)))
    res.append(f"stop drift {100 * np.linalg.norm(pos[b - 1, :2] - pos[s, :2]):.1f} cm, {land} landings in 3 s")
    continue
  s = a + int(1.0 / dt)
  hd = yaw[s:b]
  v = np.gradient(pos[s:b, :2], dt, axis=0)
  vb = np.stack([np.cos(hd) * v[:, 0] + np.sin(hd) * v[:, 1], -np.sin(hd) * v[:, 0] + np.cos(hd) * v[:, 1]], 1)
  wzm = (yaw[b - 1] - yaw[s]) / ((b - 1 - s) * dt)
  ax = int(np.argmax(np.abs(c)))
  name = ["vx+" if c[0] > 0 else "vx-", "vy", "wz"][ax]
  meas = [vb[:, 0].mean(), vb[:, 1].mean(), wzm][ax] * np.sign(c[ax])
  res.append(f"{name}{('+' if c[ax] > 0 else '-') if ax else ''} ratio {meas / TGT[name]:.2f}")
print(f"{lab}: fall {'%.1f s' % (t[fall[0]] - t[on[0]]) if len(fall) else 'none'} | " + " | ".join(res))
