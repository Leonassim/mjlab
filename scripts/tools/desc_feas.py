"""desc_feas.py [h ...]: static feasibility of a stair descent on RHPS1. Full weight on the upper (R) foot flat at h,
lower (L) foot ahead touching z=0 (toe-first up to BETA_MAX rad, flat with BETA_MAX=0.001), heel NOSE_GAP past the riser.
Reuses stair_feas.py (KNEE_LIMIT, PELVIS_MAX_DEG, TRUNK_MAX_DEG); shin check off."""
import importlib.util, sys
import numpy as np
from scipy.optimize import differential_evolution
spec = importlib.util.spec_from_file_location("sf", __import__("os").path.join(__import__("os").path.dirname(__file__), "stair_feas.py"))
sf = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf)
OVH = 0.03  # stance toe may overhang the nosing this much

def pose(x, h):
  px, py, pz, pitch, roll, chest, dx, beta = x
  q = sf.q0.copy()
  q[0:3] = [px, py - sf.W, h + pz]; q[3:7] = sf.quat_rp(roll, pitch); q[sf.qadr("CHEST_P")] = chest
  ra = np.array([0.0, -sf.W, h - sf.SOLE_Z]); rq = np.array([1.0, 0, 0, 0])
  lq = sf.quat_y(beta); R = np.zeros(9); sf.mujoco.mju_quat2Mat(R, lq); R = R.reshape(3, 3)
  toe_w = np.array([dx + sf.TOE_X, sf.W, 0.0])
  la = toe_w - R @ np.array([sf.TOE_X, 0, sf.SOLE_Z])
  res = sf.ik(q, "R", ra, rq) + sf.ik(q, "L", la, lq)
  sf.d.qpos[:] = q; sf.mujoco.mj_kinematics(sf.m, sf.d); sf.mujoco.mj_comPos(sf.m, sf.d)
  # lower heel must clear the nosing (stance toe overhang <= OVH)
  heel = (la + R @ np.array([sf.HEEL_X, 0, sf.SOLE_Z]))[0]
  return q, res + max(0, (sf.TOE_X - OVH + float(__import__("os").environ.get("NOSE_GAP", "0"))) - heel)

sf.pose = pose
sf.T = 10.0  # disables the shin/riser term (riser far away)

def solve(h, seed):
  b = [(-0.35, 0.20), (-0.10, 0.20), (0.30, 0.95), (-0.4, 1.0), (-0.2, 0.2), (-0.5, 1.2), (0.15, 0.45), (0.0, float(__import__("os").environ.get("BETA_MAX", "0.6")))]
  r = differential_evolution(sf.evaluate, b, args=(h,), seed=seed, popsize=24, maxiter=250, tol=1e-6,
                             polish=True, mutation=(0.5, 1.0), recombination=0.9)
  return r.x, sf.evaluate(r.x, h, True)

for h in map(float, sys.argv[1:]):
  x, ev = min((solve(h, s) for s in (0, 1)), key=lambda t: t[1]["f"])
  q = ev["q"]; deg = np.degrees
  top = sorted(ev["ratios"].items(), key=lambda kv: -kv[1])[:3]
  print(f"h={h:.2f} worst {ev['worst']} {ev['ratio']:.2f} | " + " ".join(f"{k}:{v:.2f}" for k, v in top) +
        f" | stance knee {deg(q['R_KNEE_P']):.0f} ankP {deg(q['R_ANKLE_P']):.0f} | swing knee {deg(q['L_KNEE_P']):.0f}"
        f" | pelvis {deg(x[3]):.0f} chest {deg(x[5]):.0f} | dx {x[6]:.2f} toe {deg(x[7]):.0f} | pen {ev['res']+ev['viol']+ev['sv']+ev['cv']+ev['tv'] if 'tv' in ev else ev['res']+ev['viol']+ev['sv']:.3f}", flush=True)
