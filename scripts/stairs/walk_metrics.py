"""walk_metrics.py <mc_rtc .bin> [label]: flat-walk quality of one mc_mujoco run (walkbench.sh), one WALK line.

Léo's criteria (2026-12-11): no jerks, feet flat (never on the edge), a minimum lift, few impacts, a calm torso.
  fall      pelvis z < 0.55 m or tilt > 25 deg
  torso     pelvis angular speed (IMU obs) per band 0.3-2 / 2-4 / 4-8 / 8-20 Hz, deg/s rms, walking and resting
  jerk      mean |action change| over 20 ms (rate-independent), leg joint target step p99 deg/20 ms
  legvib    leg joint target speed in 4-12 Hz, rms over swing and over stance samples, deg/s
  lift      per swing: peak sole height above its take-off height, median and p10, cm
  impact    landing peak Fz / body weight p90, sole vertical speed at touchdown p90 m/s
  flat      loaded sole |roll| and |pitch| p95 vs pre-arm, deg (roll = on the edge)
  track     speed along the command / command, per segment; stop drift over the last 3 s
"""

import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

_READ = """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
keep = ("FloatingBase_position_", "FloatingBase_orientation_", "qIn_", "NewRLQPController_velCmd_",
        "NewRLQPController_RL_currentAction_", "NewRLQPController_RL_q_", "LeftFootForceSensor_fz",
        "RightFootForceSensor_fz", "NewRLQPController_RL_currentObservation_1", "NewRLQPController_RL_currentObservation_5")
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == "t" or k.startswith(keep)})
"""
ROBOT = ["L_CROTCH_Y", "L_CROTCH_R", "L_CROTCH_P", "L_KNEE_P", "L_ANKLE_R", "L_ANKLE_P", "CHEST_Y", "CHEST_P",
         "R_CROTCH_Y", "R_CROTCH_R", "R_CROTCH_P", "R_KNEE_P", "R_ANKLE_R", "R_ANKLE_P", "HEAD_Y", "HEAD_P"]
LEGS = [i for i, n in enumerate(ROBOT) if n[0] in "LR"]
BANDS = ((0.3, 2), (2, 4), (4, 8), (8, 20))

m = mujoco.MjModel.from_xml_path(os.path.expanduser("~/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1/xmls/RHPS1main.xml"))
dd = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ROBOT]
feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
with tempfile.TemporaryDirectory() as d:
  out = os.path.join(d, "l.npz")
  subprocess.run(["/usr/bin/python3", "-c", _READ, sys.argv[1], out], check=True, stderr=subprocess.DEVNULL)
  z = dict(np.load(out))
lab = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(sys.argv[1])

t = z["t"]; n = len(t); dt = float(np.median(np.diff(t))); fs = 1 / dt
pos = np.stack([z[f"FloatingBase_position_{a}"] for a in "xyz"], 1)
quat = np.stack([z[f"FloatingBase_orientation_{a}"] for a in "wxyz"], 1)
q = np.stack([z[f"qIn_{i}"] for i in range(16)], 1)
qt = np.stack([z[f"NewRLQPController_RL_q_{i}"] for i in range(16)], 1)
act = np.stack([z[f"NewRLQPController_RL_currentAction_{i}"] for i in range(30)], 1)
GYRO = (57, 58, 59) if "NewRLQPController_RL_currentObservation_1000" in z else (15, 16, 17)  # 10-instant history: the newest one
w = np.degrees(np.stack([z[f"NewRLQPController_RL_currentObservation_{i}"] for i in GYRO], 1))
F = np.stack([z["LeftFootForceSensor_fz"], z["RightFootForceSensor_fz"]], 1)
vc = np.stack([z[f"NewRLQPController_velCmd_{a}"] for a in "xyz"], 1)
armed = np.abs(act).sum(1) > 0
ia = int(np.argmax(armed))
pre = slice(max(0, ia - int(fs)), ia)
BW = float(np.median(F[pre].sum(1))) if ia > 10 else float(np.median(F[:int(2 * fs)].sum(1)))

# The log quaternion is the inverse of the body orientation (memory: mc-rtc-log-quaternion-is-inverse).
qw = quat.copy(); qw[:, 1:] *= -1
R = np.zeros((n, 3, 3))
for i in range(n):
  mujoco.mju_quat2Mat(R[i].reshape(-1), qw[i])
tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
# Sole kinematics from the free base + joints.
fp = np.zeros((n, 2, 3)); fR = np.zeros((n, 2, 3, 3))
for i in range(0, n):
  dd.qpos[:3] = pos[i]; dd.qpos[3:7] = qw[i]
  for k, a in enumerate(adr):
    dd.qpos[a] = q[i, k]
  mujoco.mj_kinematics(m, dd)
  for j, b in enumerate(feet):
    fp[i, j] = dd.xpos[b]; fR[i, j] = dd.xmat[b].reshape(3, 3)
if np.abs(pos).max() < 1e-6:  # robot log: the observer gives no position. The foot that carries stays where it landed, its ankle 10 cm above a flat floor
  j = int(np.argmax(F[0])); an = np.array([0, 0, .10])
  for i in range(n):
    if F[i, 1 - j] > 1.5 * F[i, j] and F[i, 1 - j] > .3 * BW:
      an = np.r_[(pos[i - 1] + fp[i, 1 - j])[:2], .10]; j = 1 - j
    pos[i] = an - fp[i, j]
  fp += pos[:, None]
fallen = (pos[:, 2] < 0.55) | (tilt > 25)
fall = np.where(fallen & armed & (F.sum(1) > .3 * BW))[0]  # not when it hangs from the crane
end = fall[0] if len(fall) else n
ok = np.zeros(n, bool); ok[ia:end] = True
mv = ok & (np.abs(vc).max(1) > 0.03)
rest = ok & (np.abs(vc).max(1) < 1e-3) & (t > t[ia] + 3)


def segs(mask):
  e = np.diff(np.r_[0, mask.astype(int), 0])
  return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def bands(mask):
  acc = []
  for a, b in segs(mask):
    if b - a < 2 * fs:
      continue
    x = w[a:b] - w[a:b].mean(0)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), dt)
    X = X / X.sum(0) * x.var(0)
    acc.append((b - a, np.array([[X[(f >= lo) & (f < hi), k].sum() for lo, hi in BANDS] for k in range(3)])))
  if not acc:
    return np.full((3, 4), np.nan)
  W = sum(c for c, _ in acc)
  return np.sqrt(sum(c * v for c, v in acc) / W)


bw_walk, bw_rest = bands(mv), bands(rest)

# Leg target vibration: 4-12 Hz band of each leg joint's target speed, rms over that leg's swing and stance samples.
yb = np.zeros((n, len(LEGS)))
for a, b in segs(mv):
  if b - a < 2 * fs:
    continue
  v = np.degrees(np.gradient(qt[a:b, LEGS], dt, axis=0)); v -= v.mean(0)
  X = np.fft.rfft(v, axis=0); f = np.fft.rfftfreq(b - a, dt); X[(f < 4) | (f >= 12)] = 0
  yb[a:b] = np.fft.irfft(X, b - a, axis=0)
sw_v, st_v = [], []
for j in range(2):
  cols = slice(6 * j, 6 * j + 6)
  air = (F[:, j] < 30) & mv
  sw_v.append(yb[air, cols] ** 2); st_v.append(yb[~air & mv, cols] ** 2)
rms = lambda xs: np.sqrt(np.concatenate([x.ravel() for x in xs]).mean()) if sum(x.size for x in xs) else np.nan
legvib_sw, legvib_st = rms(sw_v), rms(st_v)
k20 = max(1, int(round(0.02 / dt)))
da = np.abs(act[k20:] - act[:-k20]).mean(1); da = np.r_[np.zeros(k20), da]
dq = np.degrees(np.abs(qt[k20:, LEGS] - qt[:-k20, LEGS])).max(1); dq = np.r_[np.zeros(k20), dq]

# Swings and landings per foot (sim sensors: loaded above 30 N).
lifts, pk, vz, rol, pit = [], [], [], [], []
R0 = [fR[pre, j].mean(0) if ia > 10 else fR[0, j] for j in range(2)]
for j in range(2):
  air = (F[:, j] < 30) & ok
  for a, b in segs(air):
    if b - a < 0.08 * fs or not mv[a:b].any():
      continue
    lifts.append(100 * (fp[a:b, j, 2].max() - fp[a, j, 2]))
    if b < end - int(0.2 * fs):
      pk.append(F[b:b + int(0.15 * fs), j].max() / BW)
      vz.append(-(fp[b, j, 2] - fp[max(a, b - k20), j, 2]) / (dt * (b - max(a, b - k20))))
  ld = (F[:, j] > 0.3 * BW) & ok & mv
  for i in np.where(ld)[0][::4]:
    Rr = R0[j].T @ fR[i, j]
    rol.append(abs(np.degrees(np.arctan2(Rr[2, 1], Rr[2, 2]))))
    pit.append(abs(np.degrees(np.arcsin(np.clip(-Rr[2, 0], -1, 1)))))
lifts, pk, vz = np.array(lifts), np.array(pk), np.array(vz)

# Speed tracking in the heading frame, per constant-command segment (first 1.5 s dropped).
yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
vel = np.gradient(pos[:, :2], dt, axis=0)
vh = np.stack([np.cos(yaw) * vel[:, 0] + np.sin(yaw) * vel[:, 1], -np.sin(yaw) * vel[:, 0] + np.cos(yaw) * vel[:, 1],
               np.gradient(np.unwrap(yaw), dt)], 1)
trk = []
chg = np.r_[False, np.any(np.diff(vc, axis=0) != 0, axis=1)]
for a0, b0 in segs(mv):
 cuts = [a0] + [i for i in range(a0 + 1, b0) if chg[i]] + [b0]
 for a, b in zip(cuts[:-1], cuts[1:]):
  a2 = a + int(1.5 * fs)
  if b - a2 < fs:
    continue
  c = vc[a2]; k = int(np.argmax(np.abs(c)))
  trk.append(f"{'xyz'[k]}{c[k]:+.2f}:{vh[a2:b, k].mean() / c[k]:.2f}")
stops = [s for s in segs(rest) if s[1] - s[0] > 3 * fs]
drift = 100 * np.linalg.norm(pos[stops[-1][1] - 1, :2] - pos[stops[-1][1] - int(3 * fs), :2]) if stops else np.nan


def fb(v):
  return "/".join(f"{x:.1f}" for x in v)


q10 = lambda a, p: np.quantile(a, p) if len(a) else np.nan
print(f"WALK {lab}: fall {'%.1fs' % (t[fall[0]] - t[ia]) if len(fall) else 'none'} | walk {mv.sum() * dt:.0f}s"
      f" | torso walk roll {fb(bw_walk[0])} pitch {fb(bw_walk[1])} yaw {fb(bw_walk[2])}"
      f" | rest roll {fb(bw_rest[0])} pitch {fb(bw_rest[1])}"
      f" | jerk dA20 {da[mv].mean():.3f} rest {da[rest].mean():.3f} legstep p99 {q10(dq[mv], .99):.2f}deg"
      f" | legvib 4-12Hz swing {legvib_sw:.1f} stance {legvib_st:.1f}deg/s"
      f" | lift med {np.median(lifts) if len(lifts) else np.nan:.1f} p10 {q10(lifts, .1):.1f}cm n{len(lifts)}"
      f" | impact Fz/BW p90 {q10(pk, .9):.2f} vz p90 {q10(vz, .9):.2f}"
      f" | flat roll p95 {q10(np.array(rol), .95):.1f} pitch p95 {q10(np.array(pit), .95):.1f}"
      f" | track {' '.join(trk)} | stop drift {drift:.1f}cm")
