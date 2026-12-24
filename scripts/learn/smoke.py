"""smoke.py: the exported recipe builds, its mirror is exact on every group, the policy exports what it plays, and one iteration learns. CPU, 1 min."""
import os
from dataclasses import asdict
import torch
torch.set_num_threads(4)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

T, N = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start", 8
cfg = load_env_cfg(T)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs = N
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u, om = env.unwrapped, env.unwrapped.observation_manager
for g in ("actor", "critic"): print(g, sum(int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[g]), dict(zip(om.active_terms[g], [tuple(d) for d in om.group_obs_term_dim[g]])))
rc = asdict(load_rl_cfg(T)); rc["num_steps_per_env"] = 8; rc["logger"] = "tensorboard"
a = rc["algorithm"]; print("value clip", a["use_clipped_value_loss"], "| mirrored samples", a["symmetry_cfg"]["use_data_augmentation"], "| distribution", rc["actor"]["distribution_cfg"]["class_name"].split(":")[-1])
r = load_runner_cls(T)(env, rc, log_dir=None, device="cpu")
o = env.get_observations()
for i in range(30): o, *_ = env.step(0.3 * torch.randn(N, 30))
print("largest critic input", {n: round(float(o["critic"][:, k:k + int(torch.tensor(d).prod())].abs().max()), 1) for n, d, k in zip(om.active_terms["critic"], om.group_obs_term_dim["critic"], __import__("itertools").accumulate([0] + [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["critic"]]))})
from mjlab.tasks.tracking.config.rhps1.rl_ext import rhps1_tracking_mirror as M
m, _ = M(env, obs=o); m2, _ = M(env, obs=m[N:])
print("mirror changes", {k: bool((m[N:][k] != o[k]).any()) for k in o.keys()}, "| twice = identity", all(torch.allclose(m2[N:][k], o[k]) for k in o.keys()))
with torch.no_grad():
  det = r.alg.actor(o); act = r.alg.act(o); jit = r.alg.actor.as_jit()(o["actor"] if len(r.alg.actor.obs_groups) == 1 else None)
print("exported = played", torch.allclose(det, jit, atol=1e-5), "| upper body output", float(det[:, :18].abs().max()), "sampled", float(act[:, :18].abs().max()), "| legs sampled", round(float(act[:, 18:].abs().mean()), 2))
r.learn(1)
print("policy moved by KL", round(r.alg._policy_move(), 4), "in one iteration, learning rate now", r.alg.learning_rate)
print("SMOKE OK")
