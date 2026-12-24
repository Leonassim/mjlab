"""update_data.py <checkpoint .pt> <out.pt>: one training batch's worth of rollouts (policy inputs, actions, rewards, values), for update_fit.py."""
import os, sys
from dataclasses import asdict
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T, W = int(os.environ.get("LP_N", "48")), int(os.environ.get("LP_T", "768")), 150
torch.manual_seed(int(os.environ.get("LP_SEED", "0")))
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs, cfg.seed = N, int(os.environ.get("LP_SEED", "0"))
raw = ManagerBasedRlEnv(cfg, device="cpu")
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}, map_location="cpu")
alg = runner.alg
raw.common_step_counter = 24 * int(runner.current_learning_iteration)
obs = env.get_observations(); out = {k: [] for k in ("a", "c", "act", "mu", "logp", "v", "r", "d")}
for t in range(W + T):
  with torch.no_grad():
    oa, oc = obs["actor"].clone(), obs["critic"].clone()
    a = alg.act(obs); tr = alg.transition
    obs, rew, dones, ex = env.step(a)
    if t >= W:
      to = ex.get("time_outs", torch.zeros_like(dones)).float()
      v = tr.values.squeeze(-1).clone()
      for k, x in (("a", oa), ("c", oc), ("act", a.clone()), ("mu", tr.distribution_params[0].clone()), ("logp", tr.actions_log_prob.view(-1).clone()), ("v", v),
                   ("r", rew + 0.99 * v * to), ("d", dones.float())): out[k].append(x)
with torch.no_grad(): last = alg.critic(obs).squeeze(-1)
torch.save({k: torch.stack(x) for k, x in out.items()} | {"last": last}, sys.argv[2]); print("saved", sys.argv[2])
