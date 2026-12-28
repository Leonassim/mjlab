"""swaystat.py <ckpt dir> <ckpt> [label]: the training robots stand with their targets frozen (zero action) and get one push of DV m/s towards DIR deg: frequency and damping of the sway after it.
Same reading as scripts/verify/sway.py on mc_mujoco and pushes.py on the robot, so the three plants compare without any policy. Run it as budget.py (probe.sh)."""
import os
import re

import numpy as np

src = open("scripts/stairs/budget.py").read()
src = src.replace("cfg.curriculum = {}", "cfg.curriculum = {}; [cfg.events.pop(k) for k in list(cfg.events) if 'push' in k or 'lean' in k]")
exec(compile(src[: src.index("acc = {k: []")], "budget", "exec"))
ps = open("scripts/verify/pushes.py").read()
exec(compile(ps[ps.index("def swings"): ps.index("R = {}")], "pushes", "exec"))
T0, DV, DIR = 8.0, float(os.environ.get("DV", "0.12")), np.radians(float(os.environ.get("DIR", "0")))
rob, W, act = u.scene["robot"], [], torch.zeros(N, env.num_actions)
for k in range(int((T0 + 14) / dt)):
  st.seg_cmd[:], st.seg_end[:] = 0.0, 10**9
  if k == int(T0 / dt):
    v = torch.cat([rob.data.root_link_lin_vel_w, rob.data.root_link_ang_vel_w], 1).clone()
    v[:, 0] += DV * float(np.cos(DIR)); v[:, 1] += DV * float(np.sin(DIR))
    rob.write_root_link_velocity_to_sim(v)
  with torch.no_grad():
    env.step(act)
  W.append(rob.data.root_link_ang_vel_b.cpu().numpy() * 57.3)
W = np.stack(W); a = W[:, :, 1 if abs(np.cos(DIR)) > .5 else 0]; t = np.arange(len(a)) * dt; i = int((T0 + .1) / dt)
pre = np.abs(a[i - int(2 / dt): i - int(.2 / dt)] - np.median(a[i - int(2 / dt): i - int(.2 / dt)], 0)).max(0)
R = [decay(t[i:], a[i:, j] - np.median(a[i:, j]), max(.15, 1.5 * pre[j])) for j in range(N)]; R = [r for r in R if r]
f, z, h = (np.array([r[x] for r in R]) for x in ("f", "zeta", "half"))
print(f"SWAY mjlab {label} DIR {np.degrees(DIR):.0f} dv {DV}: {len(R)} of {N} robots | {np.median(f):.2f} Hz ({f.min():.2f}-{f.max():.2f}) | damping {np.median(z):+.1f} % ({z.min():+.1f} to {z.max():+.1f}) | half gone in {np.median(h):.1f} s | speed before the push {np.median(pre):.2f} deg/s")
