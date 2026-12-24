"""landing.py <label=log.bin[:t0:t1]>...: why the foot lands faster on the robot than in simulation. Same code on both logs, walking only, encoders + IMU + foot sensors.
Per landing (contact = 60 N above the flight): height of the foot over the standing foot at contact, flat floor = 0 (encoders, command), descent speeds, moment of the contact in the planned descent."""
import os, subprocess, sys, tempfile, numpy as np, mujoco
S = os.path.dirname(os.path.abspath(__file__)) + "/../stairs/real_metrics.py"; SRC = open(S).read()
HEAD = SRC.split("# mc_log_ui only lives")[0]; N = {"__name__": "m"}; sys_argv = sys.argv; sys.argv = ["x", "x", "x"]; exec(HEAD, N); sys.argv = sys_argv
m, dd, ADR, FEET, segs, BW = (N[k] for k in ("m", "dd", "ADR", "FEET", "segs", "BW")); C = "NewRLQPController_"
def load(p):
  with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["/usr/bin/python3", "-c", """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
keep = ("RL_currentObservation_", "velCmd_", "qIn_", "qOut_", "FootForceSensor_fz")
np.savez(sys.argv[2], t=l["t"], **{k: np.asarray(v, float) for k, v in l.items() if any(x in k for x in keep) and np.asarray(v).dtype.kind in "fiu"})""", p, tmp + "/l.npz"], check=True)
    return dict(np.load(tmp + "/l.npz"))
def heights(q, ro, pi, idx):
  H = np.zeros((len(q), 2))
  for i in idx:
    a, b = ro[i] / 2, pi[i] / 2; dd.qpos[:3] = 0
    dd.qpos[3:7] = np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b)
    dd.qpos[ADR] = q[i]; mujoco.mj_kinematics(m, dd); H[i] = [dd.xpos[k][2] for k in FEET]
  return H[:, 0] - H[:, 1]
def one(lab, p, t0, t1):
  L = load(p); t = L["t"]; s = (t >= t0) & (t < t1); g = lambda k, r: np.stack([L[k + str(i)][s] for i in r], 1); dt = float(np.median(np.diff(t)))
  ig = (87, 88, 89) if C + "RL_currentObservation_1000" in L else (18, 19, 20)
  q, qo, G, cmd = g("qIn_", range(16)), g("qOut_", range(16)), g(C + "RL_currentObservation_", ig), g(C + "velCmd_", "xyz")
  F = np.stack([L[f"{a}FootForceSensor_fz"][s] for a in ("Left", "Right")], 1); mv = np.abs(cmd).max(1) > 0.1
  ro, pi = np.arctan2(-G[:, 1], -G[:, 2]), np.arcsin(np.clip(G[:, 0], -1, 1)); idx = np.where(np.convolve(mv, np.ones(201), "same") > 0)[0]
  he, hc = heights(q, ro, pi, idx), heights(qo, ro, pi, idx); sm = lambda x: np.convolve(np.gradient(x, dt), np.ones(3) / 3, "same"); R, D = [], []
  for j in (0, 1):
    e, c_ = (he, hc) if j == 0 else (-he, -hc); ve, vc = sm(e), sm(c_); rr = np.degrees(sm(ro))
    for a, b in segs(e > 0.012):
      if b - a < 30 or b + 40 >= len(e) or not mv[a]: continue
      f0 = np.median(F[a + 10:b - 5, j]); on = np.where(F[a + 10:b + 40, j] - f0 > 60)[0]; on = on[on > (b - a) // 2 - 10]
      if not len(on): continue
      k = a + 10 + on[0]; w = slice(k - 5, k + 1); u = cmd[k]; d_ = 'fwd' if u[0] > 0.1 else 'back' if u[0] < -0.1 else 'side' if abs(u[1]) > 0.1 else 'turn'
      top = a + int(np.argmax(e[a:b])); lag = 7
      D.append(d_); R.append([1e3 * e[k], 1e3 * c_[k], -ve[w].min(), -vc[k - lag - 5:k - lag + 1].min(), -vc[top:k + 20].min(), -ve[top:k + 1].min(), 1e3 * (k - top) * dt, 100 * e[a:b].max(), 1e3 * (e[k] - e[k + 8]), (rr[w] * (1 if j == 0 else -1)).mean(), (F[k:k + 30, j].max() - f0) / BW])
  R, D = np.array(R), np.array(D)
  for d_ in ("fwd", "back", "side", "turn"):
    X = R[D == d_]
    if len(X) > 2: print(f"{lab + ' ' + d_:14s}{len(X):4d} " + " ".join(f"{np.median(c):7.3f}[{np.percentile(c, 25):6.2f},{np.percentile(c, 75):6.2f}]" for c in X.T))
print(f"{'':10s} steps  " + " ".join(f"{h:>22s}" for h in ("foot over ground mm", "command over ground", "speed at contact m/s", "command speed 35ms ago", "command speed max", "foot speed max", "top to contact ms", "lift cm", "drop in 40ms mm", "body roll to foot d/s", "peak BW")))
for x in sys.argv[1:]:
  lab, r = x.split("=", 1); f = r.split(":"); one(lab, f[0], *(map(float, f[1:3]) if len(f) > 2 else (-1e9, 1e9)))
