"""lean_probe.py <model.pt>: the held pushes of RHPS1_LEAN_N in the training env, all at full share: force applied, falls, landing cost after a push. Robots: SMOKE_N, seconds: SMOKE_T."""
import os, sys, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
T = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
c = load_env_cfg(T); c.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; c.scene.num_envs = int(os.environ.get("SMOKE_N", "24"))
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(c, device="cpu"), clip_actions=12.0); r = load_runner_cls(T)(env, asdict(load_rl_cfg(T)), device="cpu")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu"); pol = r.get_inference_policy(device="cpu"); u = env.unwrapped; rob = u.scene["robot"]
u._auto_p = 1.0; obs = env.get_observations(); b = list(rob.body_names).index("BODY"); F = []; falls = lean = 0
for i in range(int(float(os.environ.get("SMOKE_T", "12")) / u.step_dt)):
  with torch.no_grad(): obs, _, _, _ = env.step(pol(obs))
  u._auto_p = 1.0; s = u._lean; f = (s["f"].norm(dim=-1) * torch.minimum(s["t"] / 0.5, (s["dur"] - s["t"]) / 0.3).clamp(0, 1)); F.append(f.clone())
  t = u.termination_manager.terminated; falls += int(t.sum()); lean += int((t & (s["t"] > 0)).sum())
F = torch.stack(F); print(f"LEAN force max {F.max():.0f} N, on {100 * (F > 1).float().mean():.0f} % of the time, falls {falls} ({lean} under a held push) in {F.shape[0] * u.step_dt:.0f} s x {u.num_envs} robots, push range {u.event_manager.get_term_cfg('push_robot').params['velocity_range']}")
