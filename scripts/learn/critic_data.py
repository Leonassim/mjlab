"""critic_data.py <checkpoint .pt> <out.npz>: rollouts of a policy in training conditions with the critic's inputs, candidate extra inputs and the
discounted return, for critic_fit.py. LP_N, LP_T, LP_SEED as in probe.py."""
import os, sys
from dataclasses import asdict
import numpy as np
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T, G = int(os.environ.get("LP_N", "48")), int(os.environ.get("LP_T", "1300")), 0.99
torch.manual_seed(int(os.environ.get("LP_SEED", "0")))
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs = N
cfg.seed = int(os.environ.get("LP_SEED", "0"))
raw = ManagerBasedRlEnv(cfg, device="cpu")
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}, map_location="cpu")
alg = runner.alg; alg.actor.eval(); alg.critic.eval()
raw.common_step_counter = 24 * int(runner.current_learning_iteration)
rob, st = raw.scene["robot"], raw._stairs

def extra():
  fp, fv = rob.data.body_link_pos_w[:, st.foot_ids], rob.data.body_link_lin_vel_w[:, st.foot_ids]
  g = rob.data.projected_gravity_b
  h = fp[..., 2] - 0.10 - raw.scene["stairs_ground"].data.hit_pos_w[:, :2, 2]
  tim = torch.stack([st.land_gap, (raw.episode_length_buf - st.last_gain).float() * raw.step_dt, st.t_go, st.t_stop], -1).clamp(0, 5)
  return {"gravity": g, "feet": torch.cat([st.load / 565.0, h, fv.flatten(1), st.air, st.up], -1).float(), "timers": tim.float(),
          "trunk": torch.cat([rob.data.root_link_lin_vel_w[:, 2:3], rob.data.root_link_pos_w[:, 2:3]], -1)}

obs = env.get_observations()
O, X, R, D, V = [], {}, [], [], []
for t in range(T):
  with torch.no_grad():
    O.append(obs["critic"].clone().half())
    for k, v in extra().items(): X.setdefault(k, []).append(v.clone())
    a = alg.act(obs); v = alg.transition.values.squeeze(-1).clone()
    obs, rew, dones, ex = env.step(a)
  to = ex.get("time_outs", torch.zeros_like(dones)).float()
  R.append(rew + G * v * to); D.append(dones.float()); V.append(v)
with torch.no_grad(): nxt = alg.critic(obs).squeeze(-1)
R, D, V = torch.stack(R), torch.stack(D), torch.stack(V)
y = torch.zeros_like(R)
for t in reversed(range(T)):
  nxt = R[t] + G * (1 - D[t]) * nxt; y[t] = nxt
k = slice(60, T - 250)
np.savez(sys.argv[2], obs=torch.stack(O)[k].numpy(), y=y[k].numpy(), v=V[k].numpy(), **{"x_" + n: torch.stack(v)[k].numpy() for n, v in X.items()})
print("saved", sys.argv[2], tuple(y[k].shape), "EV of the trained critic", float(1 - (y[k] - V[k]).var() / y[k].var()))
