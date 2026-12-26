"""legs.py <log.bin|.xz>: do the two legs agree? In single support the floor holds the sole flat, so the tilt that encoders + inertial unit give it is the error of that leg (plus its give under the foot moment, fitted). Left minus right does not depend on the inertial unit. Checked in mc_mujoco with MC_MUJOCO_RHPS1_ZERO: 0.7 deg put in gives 0.75, 1.4 gives 1.45, none 0.01; the joint cannot be told. Needs mc_log_ui (source ~/ff_drive/robot_env.sh)."""
import os, re, subprocess, sys, tempfile, lzma, shutil, numpy as np, mujoco
S = "scripts/stairs/real_metrics.py"; N = {"__name__": "m"}; p = sys.argv[1]; sys.argv = ["x", "x", "x"]; exec(open(S).read().split("# mc_log_ui only lives")[0], N)
m, dd, ADR, FEET = (N[k] for k in ("m", "dd", "ADR", "FEET")); lab = re.search(r"2026-[\d-]+\w*", p).group(0)[:60]
with tempfile.TemporaryDirectory(dir=os.path.expanduser("~/mjlab-rhps1/logs")) as tmp:
  if p.endswith(".xz"):
    with lzma.open(p) as i, open(tmp + "/l.bin", "wb") as o: shutil.copyfileobj(i, o, 1 << 24)
    p = tmp + "/l.bin"
  r = subprocess.run(["/usr/bin/python3", "-c", """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1]); n = len(l["t"])
keep = [k for k in l if (k.startswith("qIn_") and int(k[4:]) < 16) or "Accelerometer_orientation" in k or "FootForceSensor_f" in k or "FootForceSensor_c" in k or "RL_currentObservation_" in k and int(k.rsplit("_", 1)[1]) in (18, 19, 20, 87, 88, 89, 1000)]
np.savez(sys.argv[2], n=n, **{k: np.asarray(l[k], np.float32) for k in keep})""", p, tmp + "/l.npz"], capture_output=True, text=True)
  if r.returncode: sys.exit(f"{lab} unreadable {r.stderr[-120:]}")
  L = dict(np.load(tmp + "/l.npz"))
try:
  q = np.stack([L[f"qIn_{i}"] for i in range(16)], 1); Q = np.stack([L[[k for k in L if k.endswith("Accelerometer_orientation_" + c)][0]] for c in "wxyz"], 1); F = np.stack([L[a + "FootForceSensor_fz"] for a in ("Left", "Right")], 1)
except Exception as e: sys.exit(f"{lab} no signal {e} {[k for k in L][:4]}")
def tilt(k, inv):
  z = Q[k].astype(float); z = np.array([z[0], *(-z[1:] if inv else z[1:])]); dd.qpos[:3] = 0; dd.qpos[3:7] = z; dd.qpos[ADR] = q[k]; mujoco.mj_kinematics(m, dd); o = []
  for f in FEET:
    R = dd.xmat[f].reshape(3, 3); y = np.arctan2(R[1, 0], R[0, 0]); n = R[:, 2]; cx, sx = np.cos(y), np.sin(y); o += [np.degrees(np.arcsin(cx * n[0] + sx * n[1])), np.degrees(-np.arcsin(-sx * n[0] + cx * n[1]))]
  return o
M = {a: np.stack([L[f"{s}FootForceSensor_{a}"].astype(float) for s in ("Left", "Right")], 1) for a in ("cx", "cy")}
S = F[(F.min(1) > 100)].sum(1); B = np.median(S) if len(S) > 100 else 560; G = []
for j in (0, 1):  # single support, 0.1 s after it begins to 0.1 s before it ends
  on = (F[:, j] > 0.75 * B) & (F[:, 1 - j] < 45); e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); G.append([k for a, z in zip(e[::2], e[1::2]) if z - a > 56 for k in range(a + 20, z - 20, 4)])
if min(map(len, G)) < 40: sys.exit(f"{lab} single support {[len(g) for g in G]}")
g = [G[0][:: max(1, len(G[0]) // 1500)], G[1][:: max(1, len(G[1]) // 1500)]]
inv = 1  # mc_rtc logs the inverse; choosing by the smallest angle failed on 12-14 and in simulation
X, P_, R_ = [], [], []
for j in (0, 1):
  for k in g[j]: a = tilt(k, inv); X.append([1 - j, j, M["cy"][k, j], M["cx"][k, j]]); P_.append(a[2 * j]); R_.append(a[2 * j + 1])
X, P_, R_ = map(np.array, (X, P_, R_)); o = []
for y, m_ in ((P_, 2), (R_, 3)):
  A = X[:, [0, 1, m_]]; w, *_ = np.linalg.lstsq(A, y, rcond=None); w2 = np.abs(y - A @ w) < 2; w, *_ = np.linalg.lstsq(A[w2], y[w2], rcond=None); o.append((w[0], w[1], (1 / np.radians(w[2]) if abs(w[2]) > 1e-6 else 9e9), (y - A @ w)[w2].std()))
print(f"STANCE {lab} samples {len(g[0])}/{len(g[1])} | pitch L {o[0][0]:+.2f} R {o[0][1]:+.2f} L-R {o[0][0] - o[0][1]:+.2f} deg (K {o[0][2]:+.0f}, rest {o[0][3]:.2f}) | roll L {o[1][0]:+.2f} R {o[1][1]:+.2f} L-R {o[1][0] - o[1][1]:+.2f} L+R {o[1][0] + o[1][1]:+.2f} (K {o[1][2]:+.0f}, rest {o[1][3]:.2f})")
