"""lagprobe.py <label>: lag and gain from the policy's joint target to the joint, 1 and 3 Hz sines, no gravity (CPU)."""

import math
import os
import sys

import torch

torch.set_num_threads(2)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

J = ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs = 4
cfg.sim.mujoco.gravity = (0.0, 0.0, 0.0)
cfg.terminations = {}
cfg.events = {k: v for k, v in cfg.events.items() if "push" not in k}
u = ManagerBasedRlEnv(cfg, device="cpu")
u.reset()
rob = u.scene["robot"]
act = u.action_manager.get_term("joint_pos")
names = list(act.target_names)
z = rob.data.root_link_pose_w.clone()
z[:, 2] += 1.0
rob.write_root_link_pose_to_sim(z)
rob.write_root_link_velocity_to_sim(torch.zeros(4, 6))
col = [names.index("L_" + j) for j in J]
jid = [rob.joint_names.index("L_" + j) for j in J]
scale = (
  torch.as_tensor(act._scale).expand(4, len(names))
  if not isinstance(act._scale, float)
  else torch.full((4, len(names)), act._scale)
)
hold = int(float(os.environ.get("HOLD_S", "2.5")) / u.step_dt)
for f in (1.0, 3.0):
  x, y, ts = [], [], []
  for i in range(hold + int(3 / u.step_dt)):
    s = 0.02 * math.sin(2 * math.pi * f * i * u.step_dt)
    a = torch.zeros(4, len(names))
    for k, c in enumerate(col):
      a[:, c] = (s if k == int(os.environ.get("ONLY", k)) else 0.0) / scale[:, c]
    u.step(a)
    if i >= hold:
      ts.append((i + 1) * u.step_dt)
      d = getattr(rob, "_rhps1_deflection", 0.0)
      y.append((rob.data.joint_pos + d)[:, jid].mean(0).clone())
  t = torch.tensor(ts)
  Y = torch.stack(y)
  Y = Y - Y.mean(0)
  e = torch.exp(-2j * math.pi * f * t)
  H = (Y * e[:, None]).sum(0) / (0.02 * torch.sin(2 * math.pi * f * t) * e).sum()
  print(
    f"LAG {sys.argv[1]} {f:.0f} Hz "
    + " | ".join(
      f"{j} {-math.degrees(torch.angle(h)) / 360 / f * 1000:.0f} ms x{abs(h):.2f}"
      for j, h in zip(J, H, strict=True)
    )
  )
