"""skim_probe.py <policy.onnx>: CPU roll-out of a policy in the training env, stairs_skim events per start and per second of walking."""
import os, sys
import onnxruntime as ort, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.config.rhps1 import stairs as ST
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
n = cfg.scene.num_envs = int(os.environ.get("N", "32")); torch.manual_seed(0)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0); u = env.unwrapped; st = u._stairs
ses = ort.InferenceSession(sys.argv[1]); inp = ses.get_inputs()
names = u.reward_manager.active_terms; k = names.index("stairs_skim"); w = cfg.rewards["stairs_skim"].weight
obs = env.get_observations(); T = int(float(os.environ.get("SECS", "14")) / u.step_dt)
late = float(os.environ.get("LATE", "2")); prev = torch.zeros(n, dtype=torch.bool); starts = ev = evl = 0.; walk = 0; falls = 0; per = []
print("obs", tuple(obs["actor"].shape), [i.name + str(i.shape) for i in inp], "weight", w, "SKIM_T", ST.SKIM_T)
for i in range(T):
  x = obs["actor"].numpy()  # the export takes one row
  a = torch.stack([torch.as_tensor(ses.run(None, {inp[0].name: x[j:j + 1], **{y.name: torch.zeros(1, 1).numpy() for y in inp[1:]}})[0][0]) for j in range(n)])
  obs, rew, done, ex = env.step(a)
  on = ~st.arrived & ~st.paused & (u.episode_length_buf >= st.cmd_on) & (u.episode_length_buf > 2)
  starts += float((on & ~prev).sum()); prev = on; falls += int(done.sum())
  e = u.reward_manager._step_reward[:, k] / w * u.step_dt if hasattr(u.reward_manager, "_step_reward") else 0
  first = u._skim_t <= 1.5
  ev += float((e * first).sum()); evl += float((e * ~first).sum()); walk += int((on & ~first).sum())
print(f"starts {starts:.0f} | skim cost per start {ev / max(starts, 1):.2f} | later {evl / max(walk * u.step_dt, 1e-6):.3f} per s of walking | resets {falls}")
