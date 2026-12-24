"""probe.py <checkpoint .pt>: what the learner sees with this policy and its recipe (env vars already exported), on stochastic rollouts.
Critic: explained variance, size of the values and of the correction it needs, share of samples past PPO's value clip (0.2).
Rewards: mean per second, and the share of the spread of the discounted return each term brings. Actor: exploration noise per joint group.
LP_N envs (64), LP_T policy steps (1200), LP_DEV (cpu)."""
import os, sys
from dataclasses import asdict
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T, dev = int(os.environ.get("LP_N", "64")), int(os.environ.get("LP_T", "1200")), os.environ.get("LP_DEV", "cpu")
G, L = 0.99, 0.95
torch.manual_seed(int(os.environ.get("LP_SEED", "0")))
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs = N
raw = ManagerBasedRlEnv(cfg, device=dev)
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device=dev)
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}, map_location=dev)
alg = runner.alg
alg.actor.eval(); alg.critic.eval()
raw.common_step_counter = 24 * int(runner.current_learning_iteration)
rm = raw.reward_manager
names = rm.active_terms
obs = env.get_observations()
R, D, V, TO, S, M, A_ = [], [], [], [], [], [], []
for t in range(T):
  with torch.no_grad():
    a = alg.act(obs)
    v = alg.transition.values.squeeze(-1).clone()
    M.append(alg.transition.distribution_params[0].clone()); A_.append(a.clone())
    obs, rew, dones, extras = env.step(a)
  to = extras.get("time_outs", torch.zeros_like(dones)).float()
  S.append(rm._step_reward.clone() * raw.step_dt)
  R.append(rew + G * v * to); D.append(dones.float()); V.append(v); TO.append(to)
with torch.no_grad():
  vT = alg.critic(obs).squeeze(-1)
R, D, V, S, M = torch.stack(R), torch.stack(D), torch.stack(V), torch.stack(S), torch.stack(M)
V1 = torch.cat([V[1:], vT[None]])

def targets(chunk):
  A = torch.zeros_like(R)
  for t in reversed(range(T)):
    last = (t + 1) % chunk == 0 or t == T - 1
    d = R[t] + G * V1[t] * (1 - D[t]) - V[t]
    A[t] = d + (0 if last else G * L * (1 - D[t]) * A[t + 1])
  return A

def disc(x, boot=None):
  g = torch.zeros_like(x); nxt = torch.zeros_like(x[0]) if boot is None else boot
  for t in reversed(range(T)):
    nxt = x[t] + G * (1 - D[t].view(-1, *[1] * (x.dim() - 2))) * nxt
    g[t] = nxt
  return g

keep = slice(100, T - 300)
A24 = targets(24)
mc = disc(R, vT)
y, v = mc[keep].flatten(), V[keep].flatten()
print(f"value: mean {v.mean():+.1f} std {v.std():.1f} | true return (discounted) mean {y.mean():+.1f} std {y.std():.1f} | explained variance {1 - (y - v).var() / y.var():.3f}")
a = A24[keep].flatten()
print(f"correction asked from the critic (24-step target - value): rms {a.pow(2).mean().sqrt():.2f}, median |.| {a.abs().median():.2f}, past the 0.2 clip {100 * (a.abs() > 0.2).float().mean():.0f} %")
print(f"falls {int(D.sum() - torch.stack(TO).sum())}, time-outs {int(torch.stack(TO).sum())}, {N} robots x {T * raw.step_dt:.0f} s, reward per s {R[keep].mean() / raw.step_dt:.1f}")
gt = disc(S)[keep].flatten(0, 1)
tot = gt.sum(-1)
rows = []
for i, n in enumerate(names):
  cov = ((gt[:, i] - gt[:, i].mean()) * (tot - tot.mean())).mean() / tot.var()
  rows.append((float(gt[:, i].std()), n, float(S[keep][..., i].mean() / raw.step_dt), float(cov), rm.get_term_cfg(n).weight))
rows.sort(reverse=True)
print("term | mean per s | spread of its discounted return | share of the total return's variance | weight now")
for sd, n, m, c, w in rows:
  if sd > 1e-6 or abs(m) > 1e-6: print(f"  {n:26s} {m:+8.2f} {sd:7.2f} {100 * c:+6.1f} % {w:g}")
print("inactive terms:", sum(1 for r in rows if r[0] <= 1e-6 and abs(r[2]) <= 1e-6), "of", len(rows))
fc = names.index("stairs_fall_cost") if "stairs_fall_cost" in names else None
run = S.sum(-1) - (S[..., fc] if fc is not None else 0)  # everything but the one-shot fall cost
print("running reward per s: percentiles 0.1 / 1 / 5 / 50 %", [round(float((run[keep].flatten() / raw.step_dt).quantile(q)), 1) for q in (.001, .01, .05, .5)])
for fl in (-100, -50, -30):
  r2 = run.clamp(min=fl * raw.step_dt) + (S[..., fc] if fc is not None else 0)
  g2 = disc(r2)[keep].flatten()
  print(f"with a floor of {fl}/s on the running reward: spread of the return {g2.std():.1f} instead of {gt.sum(-1).std():.1f}, steps on the floor {100 * (run[keep] < fl * raw.step_dt).float().mean():.2f} %")
term = raw.action_manager.get_term(raw.action_manager.active_terms[0])
sc = torch.as_tensor(term._scale); sc = sc[0] if sc.ndim == 2 else sc.expand(term.action_dim)
sd = alg.actor.distribution.std_param.detach()
print("joint | std | noise on the target (deg) | |mean| p50 / p99 (action units)")
mu = M[keep].flatten(0, 1).abs()
for i, n in enumerate(term.target_names):
  print(f"  {n:14s} {sd[i]:.2f} {57.3 * sd[i] * sc[i]:6.2f} {mu[:, i].median():6.2f} {mu[:, i].quantile(.99) if mu.shape[0] < 2**24 else 0:6.2f}")
