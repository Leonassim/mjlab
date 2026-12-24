"""behave.py: a fingerprint of what the exported settings make the simulated robots live: every observation, reward term and end of episode over BH_T steps of
BH_N robots under fixed random actions, same seed. Two settings with the same fingerprint make the same training on this task. Used by prune.py --behave."""
import hashlib, os
import torch
torch.set_num_threads(1)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
N, T = int(os.environ.get("BH_N", "12")), int(os.environ.get("BH_T", "260"))
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs, cfg.seed = N, 3
env = ManagerBasedRlEnv(cfg, device="cpu"); torch.manual_seed(3); env.reset()
names = rm_names = env.reward_manager.active_terms; D = {}
gen = torch.Generator().manual_seed(3); a = torch.zeros(N, 30); h = hashlib.md5(); rm = env.reward_manager
for t in range(T):
  if t == T // 2 and hasattr(env, "_auto_p"): env._auto_p = 1.0  # second half with every tightening term at full weight
  a = 0.8 * a + 0.5 * torch.randn(N, 30, generator=gen)
  o, r, d, to, _ = env.step(a if t > 60 else 0 * a)
  for x in (o["actor"], o["critic"], rm._step_reward, d, to): h.update(x.float().numpy().tobytes())
  if os.environ.get("BH_DUMP"):
    for k, x in [("policy inputs", o["actor"]), ("critic inputs", o["critic"]), ("fell", d.float()), ("timed out", to.float())] + [("reward " + n, rm._step_reward[:, i]) for i, n in enumerate(names)]:
      D.setdefault(k, []).append(x.clone())
if D: torch.save({k: torch.stack(v) for k, v in D.items()}, os.environ["BH_DUMP"])
print("FINGERPRINT", h.hexdigest(), int(d.sum()))
