"""q_audit.py <mc_rtc .bin> [label]: deployment-quality audit of one mc_mujoco walk/climb (walk window = command on > 2 s,
until a fall). Trembling (leg target step, joint accel, 4-12 Hz joint speed), landings (peak sole Fz / BW), torque
saturation and bang-bang, sole tilt while loaded (feet flat), joint extremes, chest/head drift."""
import os, subprocess, sys, tempfile
import mujoco, numpy as np
_READ = """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
keep = ("FloatingBase_position_", "FloatingBase_orientation_", "qIn_", "NewRLQPController_velCmd_",
        "NewRLQPController_RL_currentAction_", "NewRLQPController_RL_q_", "LeftFootForceSensor_", "RightFootForceSensor_", "torque_")
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == "t" or k.startswith(keep)})
"""
ROBOT = ["L_CROTCH_Y", "L_CROTCH_R", "L_CROTCH_P", "L_KNEE_P", "L_ANKLE_R", "L_ANKLE_P", "CHEST_Y", "CHEST_P",
         "R_CROTCH_Y", "R_CROTCH_R", "R_CROTCH_P", "R_KNEE_P", "R_ANKLE_R", "R_ANKLE_P", "HEAD_Y", "HEAD_P"]
LEGS = [i for i, n in enumerate(ROBOT) if n[2:] in ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")]
LIM = {"KNEE_P": 108.0, "ANKLE_P": 65.0, "ANKLE_R": 45.0, "CROTCH_P": 140.0, "CROTCH_R": 100.0, "CROTCH_Y": 35.0}
m = mujoco.MjModel.from_xml_path("/home/lmoussafir/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1/xmls/RHPS1main.xml")
dd = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ROBOT]
feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
with tempfile.TemporaryDirectory() as d:
  out = os.path.join(d, "l.npz")
  subprocess.run(["/usr/bin/python3", "-c", _READ, sys.argv[1], out], check=True, stderr=subprocess.DEVNULL)
  z = dict(np.load(out))
lab = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(sys.argv[1])
t = z["t"]; n = len(t); dt = float(np.median(np.diff(t)))
pos = np.stack([z[f"FloatingBase_position_{a}"] for a in "xyz"], 1)
quat = np.stack([z[f"FloatingBase_orientation_{a}"] for a in "wxyz"], 1)
q = np.stack([z[f"qIn_{i}"] for i in range(16)], 1)
qt = np.stack([z[f"NewRLQPController_RL_q_{i}"] for i in range(16)], 1)
act = np.stack([z[f"NewRLQPController_RL_currentAction_{i}"] for i in range(30)], 1)
armed = np.abs(act).sum(1) > 0
F = np.stack([z["LeftFootForceSensor_fz"], z["RightFootForceSensor_fz"]], 1)
vc = np.stack([z[f"NewRLQPController_velCmd_{a}"] for a in "xyz"], 1)
tau = {k[7:]: z[k] for k in z if k.startswith("torque_")}
ta = t[armed][0]
moving = (np.abs(vc).sum(1) > 1e-3) & armed
ms = np.zeros(n)
for i in range(1, n):
  ms[i] = ms[i - 1] + dt if moving[i] else 0.0
fall = np.where(pos[:, 2] < 0.55)[0]
end = fall[0] - int(1.0 / dt) if len(fall) else n  # drop the last second before a fall
walk = moving & (ms > 2.0) & (np.arange(n) < end)
step = max(1, int(round(0.005 / dt))); idx = np.arange(0, n, step)
tilt = np.zeros((len(idx), 2, 2))
for k, i in enumerate(idx):
  dd.qpos[:3] = pos[i]; w, x, y, zz = quat[i]; dd.qpos[3:7] = [w, -x, -y, -zz]; dd.qpos[adr] = q[i]
  mujoco.mj_kinematics(m, dd)
  for f in range(2):
    R = dd.xmat[feet[f]].reshape(3, 3); fx = R[:, 0].copy(); fx[2] = 0; fx /= np.linalg.norm(fx)
    fy = np.array([-fx[1], fx[0], 0.0]); nrm = R[:, 2]
    tilt[k, f] = np.degrees([np.arctan2(-(nrm @ fx), nrm[2]), np.arctan2(nrm @ fy, nrm[2])])
tk = t[idx]; Fk = F[idx]; wk = walk[idx]
flat = (tk > ta - 0.5) & (tk < ta)
dtilt = tilt - tilt[flat].mean(0)
BW = float(Fk[flat].sum(1).mean())
wt = walk.sum() * dt
# trembling
k20 = max(1, int(round(0.02 / dt)))
d20 = np.degrees(np.abs(qt[k20::k20, LEGS] - qt[:-k20:k20, LEGS]))[walk[k20::k20]]
# alternation: target second difference per policy step, /4 = amplitude of a step-to-step flip, legs in swing
alt = []
for f, js in ((0, [j for j in LEGS if j < 8]), (1, [j for j in LEGS if j >= 8])):
  a = qt[::k20, js]; d2 = np.degrees(np.abs(a[2:] - 2 * a[1:-1] + a[:-2])) / 4
  sw = (walk & (F[:, f] < 30))[::k20][1:-1]
  alt.append(d2[sw])
alt = np.concatenate(alt) if sum(len(a) for a in alt) else np.zeros((1, 6))
kern = np.ones(4) / 4
qs = np.stack([np.convolve(q[:, j], kern, mode="same") for j in LEGS], 1)
qd = np.gradient(qs, t, axis=0)
qdd = np.gradient(qd, t, axis=0)
seg = qd[walk]
spec = np.abs(np.fft.rfft(seg - seg.mean(0), axis=0)) ** 2
fr = np.fft.rfftfreq(len(seg), dt)
band = lambda a, b: float(np.sqrt(spec[(fr >= a) & (fr < b)].sum() / spec[fr > 0.2].sum()))
# landings: peak Fz in 0.15 s after a 30 N rise that follows >= 0.1 s unloaded
pk, rate = [], []
for f in range(2):
  c = Fk[:, f] > 30
  for r in np.where(c[1:] & ~c[:-1])[0] + 1:
    if not wk[r] or r < 20 or c[r - 20:r].any():
      continue
    w = Fk[r:r + 30, f]
    if len(w) < 2:
      continue
    pk.append(w.max() / BW); rate.append(np.diff(w).max() / 0.005 / BW)
pk = np.array(pk)
# torque saturation and bang-bang
sat, bb = {}, 0
for nm, v in tau.items():
  g = next((k for k in LIM if nm.endswith(k)), None)
  if g is None or nm[1] != "_":
    continue
  a = np.abs(v[walk]) / LIM[g]
  sat[g] = max(sat.get(g, 0), 100 * (a >= 0.97).mean())
  if g == "KNEE_P":
    s = np.sign(v) * (np.abs(v) >= 0.9 * LIM[g])
    nz = np.where(walk & (s != 0))[0]
    for i0, i1 in zip(nz[:-1], nz[1:]):
      bb += int(s[i0] != s[i1] and (i1 - i0) * dt < 0.1)
# feet flat while loaded (> 30 % BW), after the first second of walking
ld = (Fk > 0.3 * BW) & wk[:, None]
pit = np.abs(dtilt[..., 0])[ld]; rol = np.abs(dtilt[..., 1])[ld]
ext = {nm: (np.degrees(q[walk, i].min()), np.degrees(q[walk, i].max())) for i, nm in enumerate(ROBOT)}
dr = {nm: np.degrees(np.abs(q[walk, i] - q[(t > ta - 0.5) & (t < ta), i].mean()).max()) for nm, i in (("CHEST_P", 7), ("CHEST_Y", 6), ("HEAD_P", 15), ("HEAD_Y", 14))}
print(f"{lab}: walk {wt:.1f} s, fall {'%.1f s after arm' % (t[fall[0]] - ta) if len(fall) else 'none'}, travel {np.ptp(pos[walk, 0]):.2f} m")
print(f"  trembling: leg target step mean {d20.mean():.2f} p99 {np.quantile(d20, .99):.2f} deg/20 ms | joint accel rms {np.sqrt((qdd[walk] ** 2).mean()):.0f} rad/s2 | 4-12 Hz share of leg joint speed {100 * band(4, 12):.0f} %, 12-50 Hz {100 * band(12, 50):.0f} % | swing target alternation rms {np.sqrt((alt ** 2).mean()):.2f} p99 {np.quantile(alt, .99):.2f} deg")
print(f"  landings: {len(pk)}, peak Fz/BW median {np.median(pk):.2f} p90 {np.quantile(pk, .9):.2f} max {pk.max():.2f} | loading rate p90 {np.quantile(rate, .9):.0f} BW/s")
print("  torque >= 97 % limit (% of walk): " + ", ".join(f"{g} {v:.1f}" for g, v in sorted(sat.items(), key=lambda kv: -kv[1])) + f" | knee +-90 % flips < 0.1 s: {bb / max(wt, 1e-6):.2f}/s")
print(f"  feet flat while loaded: |pitch| p50 {np.median(pit):.1f} p95 {np.quantile(pit, .95):.1f}, |roll| p50 {np.median(rol):.1f} p95 {np.quantile(rol, .95):.1f} deg (vs pre-arm)")
print("  joint ranges deg: " + ", ".join(f"{nm} {a:.0f}..{b:.0f}" for nm, (a, b) in ext.items() if nm.startswith("R_")) + " | drift from pre-arm: " + ", ".join(f"{k} {v:.0f}" for k, v in dr.items()))
