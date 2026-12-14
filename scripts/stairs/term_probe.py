"""term_probe.py <policy.onnx>: CPU roll-out in the training env (recipe sourced), reward per second of the main terms while walking,
landing peak force (body weights), pelvis roll / pitch rate. To size a weight before a run. N envs, SECS seconds."""
import os, sys
import numpy as np, onnxruntime as ort, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
n = cfg.scene.num_envs = int(os.environ.get("N", "48")); torch.manual_seed(0)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0); u = env.unwrapped; st = u._stairs
ses = ort.InferenceSession(sys.argv[1]); nm = ses.get_inputs()[0].name; run = lambda o: np.concatenate([ses.run(None, {nm: o[i:i + 1]})[0] for i in range(len(o))])
names = u.reward_manager.active_terms; obs = env.get_observations(); T = int(float(os.environ.get("SECS", "16")) / u.step_dt)
S = torch.zeros(len(names)); k = 0; pk = []; W = []; falls = 0
for i in range(T):
  obs, _, dones, ex = env.step(torch.from_numpy(run(obs["actor"].numpy())))
  go = (st.t_go > 2.0) & ~dones.bool(); falls += int((dones.bool() & ~u.termination_manager.time_outs).sum())
  S += u.reward_manager._step_reward[go].sum(0); k += int(go.sum())
  c = st.f_close.bool() & go[:, None]; pk += (st.f_peak[c] / 565.).tolist(); W.append(torch.where(go[:, None], u.scene["robot"].data.root_link_ang_vel_b, torch.nan))
W = torch.stack(W)[:, :, :2].numpy(); q = np.degrees(np.sqrt(np.nanmean(W ** 2, (0, 1)))); kz = int(.25 / u.step_dt)
low = np.stack([[np.convolve(np.nan_to_num(W[:, e, a]), np.ones(kz) / kz, "same") for a in (0, 1)] for e in range(n)]); ok = ~np.isnan(W[:, :, 0]).T
lo = [np.degrees(np.sqrt((low[:, a][ok] ** 2).mean())) for a in (0, 1)]
print(f"walk {k * u.step_dt:.0f} s, falls {falls} | landings {len(pk)} peak BW med {np.median(pk):.2f} p75 {np.quantile(pk, .75):.2f} p90 {np.quantile(pk, .9):.2f} p99 {np.quantile(pk, .99):.2f}"
      f" | roll rate {q[0]:.1f} (< 2 Hz {lo[0]:.1f}) pitch {q[1]:.1f} ({lo[1]:.1f}) deg/s")
for j in torch.argsort(S.abs(), descending=True)[:26]: print(f"  {names[j]:28s} {S[j] / k:+7.2f}/s  w {cfg.rewards[names[j]].weight}")
