"""stair_feas.py [h ...]: static feasibility of a stair step-up on RHPS1 (mjlab model).

Worst instant of a step-up: single support starts on the leading (right) foot,
flat on the step at height h, while the trailing (left) foot still touches the
lower step (flat or pivoting on its toe edge). Search pelvis pose, chest pitch,
foot spacing and toe pivot for the pose with the lowest max |tau|/limit under
static gravity, CoM over the leading sole, joint ranges and cylinder strokes respected.
"""
import importlib.util, os, sys
import numpy as np, mujoco
from scipy.optimize import differential_evolution

ROOT = "/home/lmoussafir/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1"
spec = importlib.util.spec_from_file_location("cyl", f"{ROOT}/rhps1_cylinders.py")
cyl = importlib.util.module_from_spec(spec); spec.loader.exec_module(cyl)

m = mujoco.MjModel.from_xml_path(f"{ROOT}/xmls/RHPS1main.xml")
d = mujoco.MjData(m)
G = np.array([0, 0, -9.81])
DEFAULT = {"CROTCH_Y": 0.010533, "CROTCH_R": -0.028787, "CROTCH_P": -0.271191, "KNEE_P": 0.622021,
           "ANKLE_R": 0.030652, "ANKLE_P": -0.350679}
ARMS = {"SHOULDER_P": 0.261799, "SHOULDER_R": -0.174533, "SHOULDER_Y": 0.087266, "ELBOW_P": -0.523599}
LIMITS = {"CROTCH_Y": 35, "CROTCH_R": 100, "CROTCH_P": 140, "KNEE_P": float(os.environ.get("KNEE_LIMIT", "70")), "ANKLE_R": 45, "ANKLE_P": 65,
          "CHEST_Y": 120, "CHEST_P": 120}
STROKE = {"C": (0.19478, 0.29133), "A": (0.19891, 0.29279)}
LEG = ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")
TOE_X, SOLE_Z, HEEL_X, SOLE_HW, SOLE_DY = 0.129, -0.097, -0.099, 0.065, 0.01
W = 0.10  # half foot spacing (feet 200 mm apart)
MARGIN = 0.02
TRUNK_MAX = np.radians(float(os.environ.get("TRUNK_MAX_DEG", "180")))  # pelvis pitch + chest pitch
PELVIS_MAX = np.radians(float(os.environ.get("PELVIS_MAX_DEG", "180")))  # |pelvis pitch| alone (training: stairs_trunk on pelvis AND chest)


def jid(n): return m.joint(n).id


def qadr(n): return m.jnt_qposadr[jid(n)]


q0 = m.qpos0.copy()
for s, sign in (("R", 1), ("L", -1)):
  for k, v in DEFAULT.items():
    q0[qadr(f"{s}_{k}")] = v * (sign if k in ("CROTCH_Y", "CROTCH_R", "ANKLE_R") else 1)
  for k, v in ARMS.items():
    q0[qadr(f"{s}_{k}")] = v * (sign if k in ("SHOULDER_R", "SHOULDER_Y") else 1)

legs = {s: dict(q=[qadr(f"{s}_{k}") for k in LEG], v=[m.jnt_dofadr[jid(f"{s}_{k}")] for k in LEG],
                lo=np.array([m.jnt_range[jid(f"{s}_{k}")][0] for k in LEG]),
                hi=np.array([m.jnt_range[jid(f"{s}_{k}")][1] for k in LEG]),
                foot=m.body(f"{s}_ANKLE_P_LINK").id) for s in "RL"}
in_sub = np.zeros((m.nbody, m.nbody), bool)  # in_sub[r, b]: b in subtree(r)
for b in range(m.nbody):
  in_sub[b, b] = True
  p = b
  while p:
    p = m.body_parentid[p]; in_sub[p, b] = True
hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
hname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinges]


def quat_y(a):
  return np.array([np.cos(a / 2), 0, np.sin(a / 2), 0])


def quat_rp(roll, pitch):
  qr = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0]); qp = quat_y(pitch)
  out = np.zeros(4); mujoco.mju_mulQuat(out, qp, qr); return out


def ik(q, s, tp, tq, iters=40):
  L = legs[s]; jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); e = np.zeros(6)
  for _ in range(iters):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    e[:3] = tp - d.xpos[L["foot"]]
    qc = np.zeros(4); mujoco.mju_negQuat(qc, d.xquat[L["foot"]]); qe = np.zeros(4)
    mujoco.mju_mulQuat(qe, tq, qc); v = np.zeros(3); mujoco.mju_quat2Vel(v, qe, 1.0); e[3:] = v
    if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
      break
    mujoco.mj_jacBody(m, d, jp, jr, L["foot"])
    J = np.vstack([jp[:, L["v"]], jr[:, L["v"]]])
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    q[L["q"]] = np.clip(q[L["q"]] + dq, L["lo"], L["hi"])
  return np.linalg.norm(e[:3]) + 0.1 * np.linalg.norm(e[3:])


def pose(x, h):
  px, py, pz, pitch, roll, chest, dx, beta = x
  q = q0.copy()
  q[0:3] = [px, py - W, h + pz]; q[3:7] = quat_rp(roll, pitch); q[qadr("CHEST_P")] = chest
  ra = np.array([0.0, -W, h - SOLE_Z]); rq = np.array([1.0, 0, 0, 0])
  lq = quat_y(beta); R = np.zeros(9); mujoco.mju_quat2Mat(R, lq); R = R.reshape(3, 3)
  toe_w = np.array([-dx + TOE_X, W, 0.0])
  la = toe_w - R @ np.array([TOE_X, 0, SOLE_Z])
  res = ik(q, "R", ra, rq) + ik(q, "L", la, lq)
  d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
  return q, res


def torques(support="R"):
  foot = legs[support]["foot"]; mg = m.body_mass[:, None] * G
  out = {}
  for j, n in zip(hinges, hname):
    b = m.jnt_bodyid[j]
    sel = ~in_sub[b] if in_sub[b, foot] else in_sub[b]
    mom = np.cross(d.xipos[sel] - d.xanchor[j], mg[sel]).sum(0)
    out[n] = float(d.xaxis[j] @ mom)
  return out


def strokes():
  out = {}
  for c in cyl.CYLINDERS:
    out[c[0]] = cyl.cylinder_length(m, d, c)
  return out


def evaluate(x, h, detail=False):
  q, res = pose(x, h)
  tau = torques()
  ratios = {n: abs(t) / LIMITS[n[2:] if n[1] == "_" else n] for n, t in tau.items()
            if (n[2:] if n[1] == "_" else n) in LIMITS}
  com = d.subtree_com[0]
  fx = com[0]; fy = com[1] - (-W - SOLE_DY)
  viol = max(0, HEEL_X + MARGIN - fx) + max(0, fx - (TOE_X - MARGIN)) \
    + max(0, abs(fy) - (SOLE_HW - MARGIN))
  st = strokes(); sv = 0.0
  for k, L in st.items():
    lo, hi = STROKE[k[3]]
    sv += max(0, lo + 0.002 - L) + max(0, L - (hi - 0.002))
  # leading shin vs next riser (tread T): shin x at the next nosing height must stay 2 cm behind it
  knee = d.xanchor[jid("R_KNEE_P")]; ank = d.xanchor[jid("R_ANKLE_P")]
  zn = h + h  # next nosing height
  sx = ank[0] + (knee[0] - ank[0]) * np.clip((zn - ank[2]) / max(knee[2] - ank[2], 1e-3), 0, 1)
  riser = HEEL_X - 0.01 + T  # leading heel 1 cm past the edge, next riser one tread further
  cv = max(0, sx - (riser - 0.02)) if h > 0 else 0.0
  tv = max(0, abs(x[3] + x[5]) - TRUNK_MAX) + max(0, abs(x[3]) - PELVIS_MAX)
  worst = max(ratios, key=ratios.get)
  f = ratios[worst] + 50 * (res + viol + sv + cv + tv)
  if detail:
    return dict(f=f, worst=worst, ratio=ratios[worst], res=res, viol=viol, sv=sv, cv=cv,
                ratios=ratios, q={n: q[qadr(n)] for n in hname}, com=com.copy(), strokes=st)
  return f


T = 0.27


def solve(h, seed=0):
  b = [(-0.35, 0.20), (-0.10, 0.20), (0.35, 0.95), (-0.4, 1.0), (-0.2, 0.2), (-0.5, 1.2), (0.24, 0.32), (0.0, 0.6)]
  if h == 0:
    b[6] = (0.10, 0.32)
  r = differential_evolution(evaluate, b, args=(h,), seed=seed, popsize=24, maxiter=250, tol=1e-6,
                             polish=True, mutation=(0.5, 1.0), recombination=0.9)
  return r.x, evaluate(r.x, h, True)


if __name__ == "__main__":
  for h in map(float, sys.argv[1:]):
    best = None
    for seed in (0, 1):
      x, ev = solve(h, seed)
      if best is None or ev["f"] < best[1]["f"]:
        best = (x, ev)
    x, ev = best
    q = ev["q"]; deg = np.degrees
    top = sorted(ev["ratios"].items(), key=lambda kv: -kv[1])[:4]
    print(f"h={h:.2f} f={ev['f']:.3f} worst={ev['worst']} {ev['ratio']:.2f} | top " +
          " ".join(f"{k}:{v:.2f}" for k, v in top) +
          f" | lead knee {deg(q['R_KNEE_P']):.0f} hipP {deg(q['R_CROTCH_P']):.0f} ankP {deg(q['R_ANKLE_P']):.0f}"
          f" | trail knee {deg(q['L_KNEE_P']):.0f} | chest {deg(q['CHEST_P']):.0f} pelvis pitch {deg(x[3]):.0f}"
          f" | dx {x[6]:.2f} toe pivot {deg(x[7]):.0f} | pelvis z {x[2]:.2f} | res {ev['res']:.1e} com {ev['viol']:.3f}"
          f" stroke {ev['sv']:.3f} shin {ev['cv']:.3f}", flush=True)
