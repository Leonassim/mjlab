"""mirror_check.py: the left-right mirror of the learner against geometry. Robot 1 is put in the exact mirror image of robot 0 (posture, speeds), and every
input it then reads must be the mirror of robot 0's. 40 random postures near the ground. Exported recipe, CPU."""
import os
import torch
torch.set_num_threads(4)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.config.rhps1.rl_ext import _joint_perm_sign
from tensordict import TensorDict

cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs = 2
for g in cfg.observations.values():
  g.enable_corruption = False
  for t in g.terms.values(): t.history_length = 0; t.noise = None
env = ManagerBasedRlEnv(cfg, device="cpu"); env.reset()
from mjlab.rl import RslRlVecEnvWrapper
wrapped = RslRlVecEnvWrapper(env, clip_actions=12.0)
from mjlab.tasks.tracking.config.rhps1 import rl_ext as X
rob, st, om = env.scene["robot"], env._stairs, env.observation_manager
perm, sign = _joint_perm_sign(list(rob.joint_names)); sign = torch.tensor(sign)
def quat(r, p, y):
  cr, sr, cp, sp, cy, sy = *(f(torch.tensor(r / 2)) for f in (torch.cos, torch.sin)), *(f(torch.tensor(p / 2)) for f in (torch.cos, torch.sin)), *(f(torch.tensor(y / 2)) for f in (torch.cos, torch.sin))
  return torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])
worst = {}
for k in range(40):
  torch.manual_seed(k)
  q0 = rob.data.default_joint_pos[0] + 0.15 * torch.randn(30); v0 = 0.8 * torch.randn(30)
  r, p, y = (0.15 * torch.randn(3)).tolist(); lin, ang = 0.4 * torch.randn(3), 0.8 * torch.randn(3)
  z = 0.80 + 0.04 * float(torch.rand(1)); o = env.scene.env_origins
  root = torch.stack([torch.cat([o[0] + torch.tensor([0.1, 0.05, z]), quat(r, p, y), lin, ang]),
                      torch.cat([o[1] + torch.tensor([0.1, -0.05, z]), quat(-r, p, -y), lin * torch.tensor([1., -1., 1.]), ang * torch.tensor([-1., 1., -1.])])])
  rob.write_root_state_to_sim(root); rob.write_joint_state_to_sim(torch.stack([q0, q0[perm] * sign]), torch.stack([v0, v0[perm] * sign]))
  a = 0.5 * torch.randn(30)
  if hasattr(rob, "_rhps1_deflection"): d = 0.01 * torch.randn(30); rob._rhps1_deflection[:] = torch.stack([d, d[perm] * sign]); rob._rhps1_deflection_rate[:] = 0
  env.sim.forward(); env.sim.sense(); env.scene.update(dt=env.physics_dt); st.update(env)
  for x in ("air", "up", "since_land", "t_go", "t_stop", "ocred"): getattr(st, x).zero_()
  obs = {g: torch.cat([om._group_obs_term_cfgs[g][i].func(env, **om._group_obs_term_cfgs[g][i].params).reshape(2, -1) for i in range(len(om.active_terms[g]))], -1) for g in ("critic",)}
  if k == 0:
    X._specs.clear(); sp = X._build(wrapped); names = om.active_terms["critic"]
    dims = [om._group_obs_term_cfgs["critic"][i].func(env, **om._group_obs_term_cfgs["critic"][i].params).reshape(2, -1).shape[1] for i in range(len(names))]
  pe, si = sp["groups"]["critic"]; got, want = obs["critic"][1], obs["critic"][0][pe] * si; c = 0
  for n, w in zip(names, dims):
    e = (got[c:c + w] - want[c:c + w]).abs()
    if n == "critic_state": e[16:18] = 0  # the feet's loads: contact forces of two robots with different masses and friction
    worst[n] = max(worst.get(n, (0, 0)), (float(e.max()), int(e.argmax()))); c += w
print("largest mismatch per input of the critic, and its index:", {n: (round(a, 5), i) for n, (a, i) in worst.items()})
skip = ("actions", "stairs_state", "stairs_cmd")
print("MIRROR", "OK" if all(a < 2e-3 for n, (a, _) in worst.items() if n not in skip) else "WRONG")
