"""mcm_stairs_steps.py <mc_rtc .bin> <h> [label]: footholds of an mc_mujoco stairs run (mc_mujoco_stairs.sh scene).

Scene (mc_mujoco_stairs.sh): pyramid of N=3 steps, tread T=0.27, platform 1.6 m, first riser at x=0.30; climbing
side edges x 0.30 / 0.57 / 0.84, platform to 2.44, descending edges 2.44 / 2.71 / 2.98. Per touchdown (sole load
rising through 30 N after >= 0.1 s unloaded): the supporting level (from the sole height), the sole's x extent
(pads: heel -0.1025, toe +0.1325 in the ankle-pitch frame) against that level's interval, i.e. how far the sole
hangs past an edge (cm). Also the steps taken on the floor before the first landing on the first tread.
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
        "NewRLQPController_RL_currentAction_", "LeftFootForceSensor_fz", "RightFootForceSensor_fz")
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == "t" or k.startswith(keep)})
"""
ROBOT = ["L_CROTCH_Y", "L_CROTCH_R", "L_CROTCH_P", "L_KNEE_P", "L_ANKLE_R", "L_ANKLE_P", "CHEST_Y", "CHEST_P",
         "R_CROTCH_Y", "R_CROTCH_R", "R_CROTCH_P", "R_KNEE_P", "R_ANKLE_R", "R_ANKLE_P", "HEAD_Y", "HEAD_P"]
log, H = sys.argv[1], float(sys.argv[2])
lab = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(log)
m = mujoco.MjModel.from_xml_path("/home/lmoussafir/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1/xmls/RHPS1main.xml")
dd = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ROBOT]
feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
with tempfile.TemporaryDirectory() as d:
  out = os.path.join(d, "l.npz")
  subprocess.run(["/usr/bin/python3", "-c", _READ, log, out], check=True, stderr=subprocess.DEVNULL)
  z = dict(np.load(out))
t = z["t"]
dt = float(np.median(np.diff(t)))
pos = np.stack([z[f"FloatingBase_position_{a}"] for a in "xyz"], 1)
quat = np.stack([z[f"FloatingBase_orientation_{a}"] for a in "wxyz"], 1)
q = np.stack([z[f"qIn_{i}"] for i in range(16)], 1)
F = np.stack([z["LeftFootForceSensor_fz"], z["RightFootForceSensor_fz"]], 1)
vc = np.stack([z[f"NewRLQPController_velCmd_{a}"] for a in "xyz"], 1)
fall = np.where(pos[:, 2] < 0.55)[0]
end = fall[0] if len(fall) else len(t)
on = np.where(np.abs(vc).sum(1) > 1e-3)[0]
t_on = t[on[0]] if len(on) else t[0]
# Levels: (x0, x1, z) of every horizontal surface along the walk.
E = (0.30, 0.57, 0.84, 2.44, 2.71, 2.98)
LV = [(-9.0, E[0], 0.0), (E[0], E[1], H), (E[1], E[2], 2 * H), (E[2], E[3], 3 * H), (E[3], E[4], 2 * H),
      (E[4], E[5], H), (E[5], 9.0, 0.0)]
HEEL, TOE, SOLE = -0.1025, 0.1325, -0.10
rows = []
for f in range(2):
  c = F[:, f] > 30.0
  w = int(0.1 / dt)
  for r in np.where(c[1:] & ~c[:-1])[0] + 1:
    if r < w or r + int(0.03 / dt) >= end or c[r - w:r].any() or t[r] < t_on:
      continue
    i = r + int(0.03 / dt)  # 30 ms into the load
    dd.qpos[:3] = pos[i]
    wq, x, y, zz = quat[i]
    dd.qpos[3:7] = [wq, -x, -y, -zz]  # mc_rtc logs the inverse rotation
    dd.qpos[adr] = q[i]
    mujoco.mj_kinematics(m, dd)
    R = dd.xmat[feet[f]].reshape(3, 3)
    p = dd.xpos[feet[f]]
    heel = p + R @ np.array([HEEL, 0.0, SOLE])
    toe = p + R @ np.array([TOE, 0.0, SOLE])
    xs = sorted((heel[0], toe[0]))
    zs = min(heel[2], toe[2])
    mid = 0.5 * (heel[0] + toe[0])
    # Supporting level: the one under the sole's middle whose height is closest to the sole.
    # (same-height levels on both sides: the nearest in x, so a foot hanging past a nosing stays on its tread)
    cand = sorted(LV, key=lambda L: (abs(L[2] - zs) > 0.015, abs(L[2] - zs) > 0.015 or max(0.0, L[0] - mid, mid - L[1])))
    x0, x1, zl = cand[0]
    over = max(0.0, x0 - xs[0]) + max(0.0, xs[1] - x1)
    phase = "climb" if mid < 1.64 else "descent"
    rows.append((t[r], f, zl / H if H else 0, phase, 100 * over, 100 * (xs[1] - xs[0]), mid, vc[r, 0], x1, toe[0]))
rows.sort()
first = next((k for k, r in enumerate(rows) if r[2] > 0.5), len(rows))
pre = rows[:first]
mids = {f: [r[6] for r in pre if r[1] == f] for f in range(2)}
strides = [100 * (b - a) for f in range(2) for a, b in zip(mids[f], mids[f][1:])]
print(f"{lab}: {len(rows)} landings, fall {'%.1f s' % t[fall[0]] if len(fall) else 'none'}, max x {pos[:end, 0].max():.2f} m")
print(f"  before the first tread: {first} landings in {rows[first][0] - t_on if first < len(rows) else float('nan'):.1f} s, "
      f"same-foot strides cm: " + " ".join(f"{s:.0f}" for s in strides))
for ph in ("climb", "descent"):
  o = [r[4] for r in rows if r[3] == ph and r[2] > 0.5]
  if o:
    print(f"  {ph}: {len(o)} landings on steps, sole past an edge median {np.median(o):.1f} cm, max {max(o):.1f} cm, "
          f"> 3 cm {sum(v > 3 for v in o)}/{len(o)}")
# in place: a foot's landing gaining < 3 cm along the walk over its previous landing while asked forward
inpl = {"climb": 0, "platform": 0, "descent": 0}
last = {}
for r in rows:
  f, mid = r[1], r[6]
  if f in last and r[7] > 1e-3:
    if mid - last[f] < 0.03:  # the course runs +x all the way (climb, platform, far-side descent)
      inpl["platform" if abs(r[2] - 3) < 0.5 else ("climb" if mid < 1.64 else "descent")] += 1
  last[f] = mid
# riser margin: toe to the next riser for climb landings on levels 0-2 within 30 cm of it
cl = [100 * (r[8] - r[9]) for r in rows if r[3] == "climb" and r[2] < 2.5 and 0 <= r[8] - r[9] < 0.30]
cl += [100 * (r[8] - r[9]) for r in rows if r[3] == "climb" and r[2] < 2.5 and r[8] - r[9] < 0]
# alignment on the platform: pelvis yaw and lateral offset at the last platform landing
top = [r for r in rows if abs(r[2] - 3) < 0.5]
if top:
  i = int(np.searchsorted(t, top[-1][0]))
  wq, x, y, zz = quat[i]; wq, x, y, zz = wq, -x, -y, -zz
  yaw = np.degrees(np.arctan2(2 * (wq * zz + x * y), 1 - 2 * (y * y + zz * zz)))
  al = f"top yaw {yaw:.1f} deg, lateral {100 * pos[i, 1]:.1f} cm"
else:
  al = "top -"
print(f"  extra: in-place {sum(inpl.values())} (climb {inpl['climb']}, platform {inpl['platform']}, descent {inpl['descent']}), "
      f"riser margin median {np.median(cl) if cl else float('nan'):.1f} min {min(cl) if cl else float('nan'):.1f} cm ({len(cl)}), {al}")
for r in rows:
  if r[2] > 0.5 or r[3] == "descent":
    print(f"    t {r[0]:5.1f} {'LR'[r[1]]} level {r[2]:.0f} {r[3]:7s} past edge {r[4]:4.1f} cm (sole x {r[6] - r[5] / 200:.2f}..{r[6] + r[5] / 200:.2f})")
