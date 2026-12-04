"""pose_gen.py climb|desc out.npz h [h ...]: static stair poses from stair_feas.py / desc_feas.py, for pose_rewards.py.

Saves per height the full qpos (feas frame: walking +x, lower ground z=0, step top z=h), the hinge joint names
and the nosing x. Climb: lead heel 1 cm past the nosing. Desc: stance toe overhang 3 cm, NOSE_GAP for the lower heel.
"""
import importlib.util
import os
import sys

import numpy as np

mode, out, hs = sys.argv[1], sys.argv[2], [float(h) for h in sys.argv[3:]]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]  # desc_feas loops over argv heights at import
if mode == "climb":
  spec = importlib.util.spec_from_file_location("sf", f"{here}/stair_feas.py")
  sf = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf)
  solve, pose, nose = sf.solve, sf.pose, sf.HEEL_X - 0.01
else:
  spec = importlib.util.spec_from_file_location("df", f"{here}/desc_feas.py")
  df = importlib.util.module_from_spec(spec); spec.loader.exec_module(df)
  sf, solve, pose, nose = df.sf, df.solve, df.pose, df.sf.TOE_X - df.OVH
m = sf.m
qs, ratios = [], []
for h in hs:
  x, ev = min((solve(h, s) for s in (0, 1)), key=lambda t: t[1]["f"])
  q, _ = pose(x, h)
  qs.append(q.copy()); ratios.append(ev["ratio"])
  print(f"{mode} h {h:.3f}: torque ratio {ev['ratio']:.2f} ({ev['worst']}), R knee {np.degrees(q[sf.qadr('R_KNEE_P')]):.0f} deg", flush=True)
names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != 0]
adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] != 0]
np.savez(out, q=np.array(qs), h=np.array(hs), names=np.array(names), adr=np.array(adr), nose=nose, ratio=np.array(ratios))
