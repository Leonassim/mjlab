"""Plays a climbing policy in the env of a recipe: what each reward pays per second when it climbs, waits in front of the obstacle or walks on flat ground, and how high the toe passes.
A recipe whose wait pays more than its climb teaches to stop (vm1, 2026-12-28). Half of the robots receive a zero command near an obstacle: they wait, and the rewards still see the command.
  GATE_ENV=scripts/stairs/recipe.env THREADS=4 bash scripts/stairs/probe.sh climb_pay.py --onnx checkpoints/rhps1/x/policy.onnx -- RHPS1_...=...
"""
import argparse, math, time
import numpy as np, onnxruntime as ort, torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.tracking.config.rhps1 import stairs as ST

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--envs", type=int, default=64)
ap.add_argument("--secs", type=float, default=20)
ap.add_argument("--label", default="")
a = ap.parse_args()
TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
torch.manual_seed(7)
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs, cfg.seed = a.envs, 7
load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u, N = env.unwrapped, a.envs
st, RM, om = u._stairs, u.reward_manager, u.observation_manager
place, i = {}, 0
for t, d in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
  place[t] = (i, i + math.prod(d))
  i += math.prod(d)
so = ort.SessionOptions()
so.intra_op_num_threads = 2
ses = ort.InferenceSession(a.onnx, so)
inp = ses.get_inputs()[0]
assert inp.shape[-1] == i, f"policy {inp.shape[-1]} inputs, env {i}"


def play(x):
  x = x.numpy()
  if isinstance(inp.shape[0], int):
    return torch.from_numpy(np.concatenate([ses.run(None, {inp.name: r[None]})[0] for r in x]))
  return torch.from_numpy(ses.run(None, {inp.name: x})[0])


waits = torch.arange(N) < N // 2
since = torch.full((N,), 1e3)
pay = {k: torch.zeros(len(RM.active_terms) + 1) for k in ("climb", "wait", "walk")}
n = dict.fromkeys(pay, 0.0)
falls = dict.fromkeys(pay, 0)
arrived, niter, wall = 0, [], time.time()
air = torch.zeros(N, 2, dtype=torch.bool)
z0, lift, toe = torch.zeros(N, 2), torch.zeros(N, 2), torch.full((N, 2), 9.0)
up, flat, hits = [], [], 0
T = int(a.secs / u.step_dt)
pts = torch.tensor(ST._SOLE_PTS)
obs = env.get_observations()
for _ in range(T):
  x = obs["actor"].float().clone()
  z = u.scene["stairs_scan"].data.hit_pos_w[..., 2]
  since = torch.where(z.amax(-1) - z.amin(-1) > 0.015, torch.zeros(N), since + u.step_dt)
  near = since < 1.0
  lo, hi = place["velocity_command"]
  x[(near & waits), lo:hi] = 0.0
  obs, rew, done, _ = env.step(play(x))
  go = u.episode_length_buf >= st.cmd_on
  terms = torch.cat([RM._step_reward, rew[:, None] / u.step_dt], 1)
  dead = done.bool() & u.termination_manager.terminated
  for k, m in (("climb", near & ~waits & go), ("wait", near & waits & go), ("walk", ~near & go)):
    pay[k] += terms[m].sum(0)
    n[k] += float(m.sum())
    falls[k] += int((dead & m).sum())
  arrived += int(st.arrived_now.sum())
  niter.append(u.sim.data.solver_niter.float().clone() if hasattr(u.sim.data, "solver_niter") else torch.zeros(1))
  # swings: lift of the lowest end of the sole, toe over the edge while the edge lies between the ankle and the toe
  rob = u.scene["robot"].data
  p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  tz = p[..., 2] + ST._rotate(q[:, :, None].expand(-1, -1, 2, -1), pts.expand(N, 2, 2, 3))[..., 2][..., 1]
  win, h, _ = ST._edge_cells(u, 0.0)
  d = (u.scene["stairs_scan"].data.hit_pos_w[:, None, :, :2] - p[:, :, None, :2]).norm(dim=-1)
  under = h.gather(-1, d.argmin(-1, keepdim=True))[..., 0]
  top = torch.where(win, h, torch.full_like(h, -1e3)).amax(-1)
  on = win.any(-1) & (top > under + 0.02)
  now = st.load <= 10.0
  start, land = now & ~air, ~now & air
  low = ST._sole_low(u)
  z0, lift, toe = torch.where(start, low, z0), torch.where(start, torch.zeros_like(lift), lift), torch.where(start, torch.full_like(toe, 9.0), toe)
  lift = torch.where(now, torch.maximum(lift, low - z0), lift)
  toe = torch.where(now & on, torch.minimum(toe, tz - top), toe)
  ok = land & ~done.bool()[:, None] & go[:, None] & ~(near & waits)[:, None]
  rise = low - z0
  up += (100 * torch.stack([toe, rise, lift], -1)[ok & (rise > 0.025) & (toe < 1.0)]).tolist()
  hits += int((ok & (rise < 0.015) & (toe < 0.0)).sum())  # toe under the edge ahead: the foot stops against the front face
  flat += (100 * lift[ok & ~near[:, None] & (rise.abs() < 0.01) & (lift > 0.005)]).tolist()
  air = now & ~done.bool()[:, None]
  since = torch.where(done.bool(), torch.full_like(since, 1e3), since)

L = a.label or "PAY"
ni = torch.stack(niter).flatten()
wall = (time.time() - wall) / T
print(f"{L} | {N} robots, {a.secs:.0f} s | falls per robot and minute: " + " ".join(f"{k} {falls[k] / max(1.0, n[k] * u.step_dt / 60):.2f}" for k in pay)
      + f" | arrivals {arrived} | contact solver: {float(ni.mean()):.1f} iterations, 99 % under {float(ni.quantile(0.99)):.0f} | {wall:.2f} s per step")
if up:
  U = np.array(up)
  print(f"{L} | {len(U)} feet put on a higher level (rise {np.median(U[:, 1]):.1f} cm): toe over the edge {np.median(U[:, 0]):.1f} cm (worst tenth {np.quantile(U[:, 0], .1):.1f}), under 1 cm {np.mean(U[:, 0] < 1):.0%}"
        f" | feet stopped against the front face {hits}")
if flat:
  print(f"{L} | {len(flat)} steps on flat ground: lift {np.median(flat):.1f} cm (worst tenth {np.quantile(flat, .1):.1f})")
v = {k: pay[k] / max(1.0, n[k]) for k in pay}
print(f"{L} | pay per second {'climb':>14} {'wait':>8} {'walk':>8}")
for j, t in sorted(enumerate(RM.active_terms + ["TOTAL"]), key=lambda e: float(v["climb"][e[0]] - v["wait"][e[0]])):
  c = [float(v[k][j]) for k in v]
  if t == "TOTAL" or abs(c[0] - c[1]) > 0.4 or max(map(abs, c)) > 2:
    print(f"{L} | {t:26s} {c[0]:+7.1f} {c[1]:+8.1f} {c[2]:+8.1f}")
print(f"{L} DONE")
