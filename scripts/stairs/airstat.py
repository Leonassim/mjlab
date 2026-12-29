"""airstat.py <checkpoint.pt> <label>: how long the feet stay in the air in the training env (recipe through probe.sh, no push) and what the terms on the rhythm pay. SMOKE_N robots, SMOKE_T seconds,
NOISE=1 with the exploration noise of the checkpoint. Lines: AIR (percentiles of the time in the air per landing, longest `up` before the landing, time between landings, share under some limits), RATE (reward per second)."""
import os, sys
from dataclasses import asdict
import torch

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
N, T = int(os.environ.get("SMOKE_N", "32")), float(os.environ.get("SMOKE_T", "20"))
torch.manual_seed(int(os.environ.get("SEED", "0")))
if os.environ.get("PUSHED", "0") != "1":
  os.environ.update(RHPS1_PUSH_SCALE="0", RHPS1_PUSH_XY="0", RHPS1_LEAN_N="0", RHPS1_STAIRS_PUSH_START_P="0")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

K = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
cfg = load_env_cfg(K); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = N
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
r = load_runner_cls(K)(env, asdict(load_rl_cfg(K)), device="cpu"); r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu")
u = env.unwrapped; st, rm, dt, NM = u._stairs, u.reward_manager, u.step_dt, list(u.reward_manager.active_terms)
noise = os.environ.get("NOISE", "0") == "1"; pol = r.get_inference_policy(device="cpu"); act = r.alg.actor if hasattr(r.alg, "actor") else None
env.reset(); obs = env.get_observations()
air, upm, gap, R, falls, um = [], [], [], [], 0, torch.zeros(N, 2)
for i in range(int(T / dt)):
  u._auto_p = 1.0
  up0 = st.up.clone()
  with torch.no_grad():
    a = act(obs, stochastic_output=True) if noise and act is not None else pol(obs)
    obs, _, done, _ = env.step(a)
  um = torch.maximum(um, up0)
  if i > 1 / dt:
    m = st.land & (st.swing_land > 0.1)
    air += st.swing_land[m].tolist(); upm += um[m].tolist(); gap += st.land_gap[m.any(-1)].tolist(); R.append(rm._step_reward.mean(0).clone())
    falls += int(u.termination_manager.terminated.sum())
  um = torch.where(st.land | done[:, None].bool(), torch.zeros_like(um), um)
q = lambda x, f: sorted(x)[int(f * (len(x) - 1))] if x else float("nan")
L = sys.argv[2]; P = (.05, .25, .5, .75, .95)
print(f"AIR {L}: {len(air)} landings, {falls} falls | in the air " + " ".join(f"{q(air, f):.2f}" for f in P) + " | up " + " ".join(f"{q(upm, f):.2f}" for f in P) + " | between landings " + " ".join(f"{q(gap, f):.2f}" for f in P)
      + " | in the air under " + " ".join(f"{k}: {100 * sum(x <= k for x in air) / max(1, len(air)):.0f} %" for k in (.5, .6, .7, .8, 1.0, 1.2)))
R = torch.stack(R).mean(0); print(f"RATE {L} total {R.sum():+.1f} | " + " | ".join(f"{NM[j]} {R[j]:+.2f}" for j in sorted(range(len(NM)), key=lambda j: -abs(float(R[j]))) if abs(float(R[j])) > .3 or NM[j] in ("stairs_cadence", "stairs_lswing", "stairs_long_swing", "stairs_air")))
