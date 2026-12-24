"""real_metrics.py <log.bin> <label>: one REAL line, the same sensor-only numbers on a robot log and on a mc_mujoco log.

Walking only. Leg targets / encoders / pelvis rates 2-6 Hz (deg/s), swing sole descent speed at contact (m/s, encoders + IMU)
and peak load in the 150 ms after it (BW), foot lift (cm). Robot 2026-12-14: docs/data/real_2026-12-14.txt.
Optional t0 t1 [s] restrict the log.
"""
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path(os.path.expanduser("~/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1/xmls/RHPS1main.xml"))
dd = mujoco.MjData(m)
J = ["L_CROTCH_Y", "L_CROTCH_R", "L_CROTCH_P", "L_KNEE_P", "L_ANKLE_R", "L_ANKLE_P", "CHEST_Y", "CHEST_P",
     "R_CROTCH_Y", "R_CROTCH_R", "R_CROTCH_P", "R_KNEE_P", "R_ANKLE_R", "R_ANKLE_P", "HEAD_Y", "HEAD_P"]
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, 3, n)] for n in J]
FEET = [mujoco.mj_name2id(m, 1, b) for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
LEG, BW = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13], 565.0
C = "NewRLQPController_"


def segs(x):
  d = np.diff(np.r_[0, x.astype(int), 0])
  return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# mc_log_ui only lives in the system Python, mujoco only in this one.
with tempfile.TemporaryDirectory() as tmp:
  subprocess.run(["/usr/bin/python3", "-c", """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
keep = ("NewRLQPController_RL_", "NewRLQPController_velCmd_", "qIn_", "FootForceSensor_fz")
np.savez(sys.argv[2], t=l["t"], **{k: np.asarray(v, float) for k, v in l.items()
         if any(x in k for x in keep) and np.asarray(v).dtype.kind in "fiu"})""", sys.argv[1], tmp + "/l.npz"], check=True)
  log = dict(np.load(tmp + "/l.npz"))
t = np.array(log["t"], float)
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (-1e9, 1e9)
s = (t >= t0) & (t < t1)
g = lambda k, r: np.stack([np.array(log[k + str(i)], float)[s] for i in r], 1)
dt = float(np.median(np.diff(t)))
deep = C + "RL_currentObservation_1000" in log  # 10 instants of every term, oldest first: the newest gyro and gravity
IW, IG = ((57, 58, 59), (87, 88, 89)) if deep else ((15, 16, 17), (18, 19, 20))
q, qt, w = g("qIn_", range(16)), g(C + "RL_q_", range(16)), np.degrees(g(C + "RL_currentObservation_", IW))
G, cmd = g(C + "RL_currentObservation_", IG), g(C + "velCmd_", "xyz")
F = np.stack([np.array(log[f"{a}FootForceSensor_fz"], float)[s] for a in ("Left", "Right")], 1)

mv = np.abs(cmd).max(1) > 0.1
walk = [(a, b) for a, b in segs(mv) if (b - a) * dt > 2]


A = g(C + "RL_currentAction_", range(30))
st = ~mv & (np.abs(A).sum(1) > 0)
rest = [(a + int(1.5 / dt), b) for a, b in segs(st) if (b - a) * dt > 2.5]  # armed, standing, 1.5 s after the stop


def band(x, walk=walk, hi=6):
  if not walk:
    return np.nan
  out = []
  for a, b in walk:
    y = x[a:b] - x[a:b].mean(0)
    X = np.abs(np.fft.rfft(y * np.hanning(len(y))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(y), dt)
    out.append((X[(f >= 2) & (f < hi)].sum(0) / X.sum(0) * y.var(0)).mean())
  return np.sqrt(np.average(out, weights=[b - a for a, b in walk]))


ro, pi = np.arctan2(-G[:, 1], -G[:, 2]), np.arcsin(np.clip(G[:, 0], -1, 1))
H = np.zeros((len(q), 2))
for i in np.where(np.convolve(mv, np.ones(201), "same") > 0)[0]:
  a, b = ro[i] / 2, pi[i] / 2
  dd.qpos[:3] = 0
  dd.qpos[3:7] = np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b)
  dd.qpos[ADR] = q[i]
  mujoco.mj_kinematics(m, dd)
  H[i] = [dd.xpos[k][2] for k in FEET]
V, K, L = [], [], []
for j in (0, 1):
  h = H[:, j] - H[:, 1 - j]
  v = np.convolve(np.gradient(h, dt), np.ones(3) / 3, "same")
  for a, b in segs(h > 0.012):  # flight from the kinematics, the left sensor's zero jumps
    if b - a < 30 or b + 40 >= len(h) or not mv[a]:
      continue
    f0 = np.median(F[a + 10 : b - 5, j])
    on = np.where(F[a + 10 : b + 40, j] - f0 > 60)[0]
    on = on[on > (b - a) // 2 - 10]
    if not len(on):
      continue
    c = a + 10 + on[0]
    V.append(-v[c - 5 : c + 1].min())
    K.append((F[c : c + 30, j].max() - f0) / BW)
    L.append(100 * h[a:b].max())
p = lambda x, n: np.percentile(x, n) if len(x) else np.nan
print(f"REAL {sys.argv[2]:24s} {'FALL' if G[mv, 2].max() > -0.8 else 'ok  '} 2-6Hz target {band(np.degrees(np.gradient(qt[:, LEG], dt, axis=0))):4.1f}"
      f" enc {band(np.degrees(np.gradient(q[:, LEG], dt, axis=0))):4.1f} body {band(w):4.1f} deg/s | rest 2-10Hz enc {band(np.degrees(np.gradient(q[:, LEG], dt, axis=0)), rest, 10):4.1f} body {band(w, rest, 10):4.1f} | contact speed med {p(V, 50):.3f}"
      f" p90 {p(V, 90):.3f} m/s | peak med {p(K, 50):.2f} p90 {p(K, 90):.2f} BW | lift med {p(L, 50):.1f} cm | steps {len(V)}")
