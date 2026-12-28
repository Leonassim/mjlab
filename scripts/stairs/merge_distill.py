"""merge_distill.py: two policies become one. DAgger from a walking policy (ten instants of history, blind) and a climbing policy (V3 inputs + map) to one network
with the inputs of the walk: near an obstacle it copies the climber, elsewhere the walker.

Why not PPO from the walk with the map switched on: vp1 and vp2 learnt to stop in front of the blocks (level stuck at 1.5 cm). Here the student starts as the walker, with the
climber's eye (map normaliser and scan encoder) whose output is not listened to at first, so step 0 walks exactly as before.
Who teaches: the climber where the map the student reads shows more than --relief m of height difference, noise apart (a ghost counts, an obstacle hidden from the map does not: the
choice must be visible to the student), the walker elsewhere. Both read the inputs the student has: same noise, same wrong map; the walker sees a flat map. The climber's command is the direction only. The climber balances with its upper body too (its outputs there set to zero, 46 robots of 64 fall in 4 s
against 12): the student acts on the thirty joints, the upper body starting at zero as in the walk (RHPS1_LEGS_ONLY=0). The critic learns meanwhile the value of the student under
the recipe's rewards, so that PPO can go on from the checkpoint.

  through merge_distill.sh (recipe + level file):
  python merge_distill.py --walk <ckpt.pt> --climb <ckpt.pt> --tag vm1 [--envs 4096] [--iters 1500]
--teacher: no learning, the teachers play; its falls and arrivals must be those of their own trainings before anything is copied. Half of the robots stop in front of the obstacles
(the walker with a zero command) and the pay of every reward is printed for climbing, waiting and walking: PPO goes on from the merged policy only if climbing pays more than waiting.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.rhps1 import learner
from mjlab.tasks.tracking.config.rhps1 import stairs as ST

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
ap = argparse.ArgumentParser()
ap.add_argument("--walk", required=True, help="walker (.pt): the student's start")
ap.add_argument("--climb", required=True, help="climber (.pt), 451 inputs")
ap.add_argument("--tag", required=True)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--beta0", type=float, default=0.7, help="share of the steps played by the teacher at the start")
ap.add_argument("--beta-iters", type=int, default=400)
ap.add_argument("--relief", type=float, default=0.015)
ap.add_argument("--mb", type=int, default=8)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--save", type=int, default=250)
ap.add_argument("--teacher", action="store_true")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
dev = a.device

cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs = a.envs
rl = load_rl_cfg(TASK)
rl.max_iterations = a.iters
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev), clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(rl), device=dev)
infos = runner.load(a.walk, map_location=dev)
it0 = int(torch.load(a.walk, map_location="cpu", weights_only=False)["iter"])
u = env.unwrapped
st = u._stairs
om = u.observation_manager
place = {}
i = 0
for t, d in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"]):
  place[t] = (i, i + math.prod(d))
  i += math.prod(d)
S0, S1 = place["height_scan"]
assert S0 == 1020 and S1 == i, place

student = runner.alg.get_policy()
walker = copy.deepcopy(student).eval()
UP = 18  # upper-body joints first, then the twelve of the legs
assert not learner.LEGS_ONLY
C = torch.load(a.climb, map_location="cpu", weights_only=False)["actor_state_dict"]
nc = C["obs_normalizer._mean"].shape[1]
assert nc == 126 + S1 - S0, nc
climber = copy.deepcopy(student).eval()
for k in ("_mean", "_var", "_std"):
  setattr(climber.obs_normalizer, k, torch.zeros(1, nc, device=dev))
climber.mlp[0] = torch.nn.Linear(C["mlp.0.weight"].shape[1], C["mlp.0.weight"].shape[0], device=dev)
climber.load_state_dict({k: v.to(dev) for k, v in C.items()}, strict=True)
for m in (walker, climber):
  for p in m.parameters():
    p.requires_grad_(False)


def last(x, term, k=1):
  """The newest k instants of a term, oldest first."""
  lo, hi = place[term]
  return x[:, hi - k * (hi - lo) // 10 : hi]


def climber_view(x):
  cmd = (last(x, "velocity_command", 5) / 0.6).clamp(-1.0, 1.0)  # its slowest speed and above: the direction
  return torch.cat([last(x, "base_lin_vel", 5), last(x, "base_ang_vel"), last(x, "projected_gravity"), last(x, "joint_pos"), last(x, "joint_vel"), last(x, "actions"), cmd, x[:, S0:S1]], -1)


def walk(x):
  y = walker({"actor": x}).clone()
  y[:, :UP] = 0.0
  return y


def flat_map():
  ankle = u.scene["robot"].data.body_link_pos_w[:, st.foot_ids, 2]
  sole = torch.where(st.load[:, 0] >= st.load[:, 1], ankle[:, 0], ankle[:, 1]) + ST._SOLE_PTS[0][2]
  return (u.scene["stairs_scan"].data.pos_w[:, 2] - sole - ST.SCAN_OFFSET)[:, None].expand(-1, S1 - S0)


def shown():
  """An obstacle in the map the student reads, noise apart."""
  p = u.scene["stairs_scan"].data.hit_pos_w
  near = p[..., 2].amax(-1) - p[..., 2].amin(-1) > a.relief
  w = getattr(u, "_scan_wrong", None)
  if w is None:
    return near
  kind, b = w["kind"] * w["on"], w["box"]
  d, c, s = p[..., :2] - b[:, None, :2], torch.cos(b[:, 2:3]), torch.sin(b[:, 2:3])
  ghost = (((c * d[..., 0] + s * d[..., 1]).abs() < b[:, 3:4]) & ((c * d[..., 1] - s * d[..., 0]).abs() < b[:, 4:5])).any(-1)
  return (near & (kind != ST.WRONG_KINDS.index("blind"))) | (ghost & (kind == ST.WRONG_KINDS.index("ghost")))


def say(line):
  print(line, flush=True)
  with open(log_dir / "merge.log", "a") as f:
    f.write(line + "\n")


# The climber's eye on the walker's body: at the start the map changes nothing.
with torch.no_grad():
  x = env.get_observations()["actor"].clone()
  x[:, S0:S1] = flat_map()
  zw = walker.scan_encoder(walker.obs_normalizer(x)[:, S0:S1]).mean(0)
  w0 = student.mlp[0]
  w0.bias += w0.weight[:, S0:] @ zw
  w0.weight[:, S0:] = 0.0
  for k in ("_mean", "_var", "_std"):
    getattr(student.obs_normalizer, k)[:, S0:S1] = getattr(climber.obs_normalizer, k)[:, 126:]
  student.scan_encoder.load_state_dict(climber.scan_encoder.state_dict())
  out = [m for m in student.mlp if isinstance(m, torch.nn.Linear)][-1]
  out.weight[:UP], out.bias[:UP] = 0.0, 0.0
  student.distribution.std_param[:UP] = climber.distribution.std_param[:UP]
  gap = (student({"actor": x}) - walk(x)).abs().max()
print(f"graft: largest change of a target {float(gap):.3f} action units", flush=True)
# The critic saw quiet maps only: same function at the mean map, no slope along it, range of the climber's map.
critic = runner.alg.critic
cp, i = {}, 0
for t, d in zip(om.active_terms["critic"], om.group_obs_term_dim["critic"]):
  cp[t] = (i, i + math.prod(d))
  i += math.prod(d)
c0, c1 = cp["height_scan"]
with torch.no_grad():
  critic.mlp[0].weight[:, c0:c1] = 0.0
  for k in ("_mean", "_var", "_std"):
    getattr(critic.obs_normalizer, k)[:, c0:c1] = getattr(climber.obs_normalizer, k)[:, 126:]

train = [p for n, p in student.named_parameters() if "obs_normalizer" not in n and "distribution" not in n]
opt = torch.optim.Adam(train, lr=a.lr)
copt = torch.optim.Adam([p for n, p in critic.named_parameters() if "obs_normalizer" not in n], lr=a.lr)
gamma, lam = rl.algorithm.gamma, rl.algorithm.lam

log_dir = Path("logs/rsl_rl/rhps1_tracking") / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{a.tag}"
log_dir.mkdir(parents=True, exist_ok=True)
doc = None
try:
  assert not a.teacher
  from mjlab.utils.training_doc import TrainingDoc

  doc = TrainingDoc(SimpleNamespace(env=cfg, agent=rl), log_dir)
  doc.start(Path(a.walk))
except Exception as e:  # the sheet is a convenience, never a reason to stop
  print("training sheet off:", e)
say(f"merge_distill {a.tag}: walker {a.walk} (iter {it0}), climber {a.climb}, {a.envs} envs, log {log_dir}")

obs = env.get_observations()
waits = torch.zeros(a.envs, dtype=torch.bool, device=dev)
waits[: a.envs // 2] = a.teacher
RM = u.reward_manager
pay = {k: torch.zeros(len(RM.active_terms) + 1, device=dev) for k in ("climb", "wait", "walk")}
near = torch.zeros(a.envs, dtype=torch.bool, device=dev)
since = torch.full((a.envs,), 1e3, device=dev)  # s since the climber last had the lead
t0 = time.time()
stat = {}
for it in range(1, a.iters + 1):
  beta = 1.0 if a.teacher else a.beta0 * max(0.0, 1.0 - (it - 1) / max(1, a.beta_iters))
  play_t = torch.rand(a.envs, 1, device=dev) < beta  # one player per robot and per iteration
  for g in opt.param_groups:
    g["lr"] = a.lr * (1.0 - 0.8 * (it - 1) / a.iters)
  B = {k: [] for k in ("x", "c", "y", "r", "d", "v", "g")}
  for _ in range(a.steps):
    x = obs["actor"]
    with torch.no_grad():
      near = shown()
      since = torch.where(near, torch.zeros_like(since), since + u.step_dt)
      lead = near | (since < 1.0)  # the climber finishes its step
      xw = x.clone()
      xw[:, S0:S1] = flat_map()
      y = torch.where(lead[:, None], climber({"actor": climber_view(x)}), walk(xw))
      if a.teacher:
        xs = xw.clone()
        lo, hi = place["velocity_command"]
        xs[:, lo:hi] = 0.0
        y = torch.where((lead & waits)[:, None], walk(xs), y)
      act = torch.where(play_t, y, student({"actor": x}))
      v = critic(obs)
    B["x"].append(x.clone())
    B["c"].append(obs["critic"].clone())
    B["y"].append(y.clone())
    B["g"].append(lead)
    B["v"].append(v.squeeze(-1))
    obs, rew, done, extras = env.step(act)
    if a.teacher:
      go = u.episode_length_buf >= st.cmd_on
      terms = torch.cat([RM._step_reward, rew[:, None] / u.step_dt], 1)
      for k, m in (("climb", lead & ~waits & go), ("wait", lead & waits & go), ("walk", ~lead & go)):
        pay[k][:-1] += terms[m, :-1].sum(0)
        pay[k][-1] += terms[m, -1].sum()
        stat["p_" + k] = stat.get("p_" + k, 0.0) + float(m.sum())
    r = rew.clone()
    if "time_outs" in extras:
      r += gamma * v.squeeze(-1) * extras["time_outs"].to(dev)
    B["r"].append(r)
    B["d"].append(done.float())
    since = torch.where(done.bool(), torch.full_like(since, 1e3), since)
    for k, m in (("climb", lead & ~waits), ("walk", ~lead)):
      stat[k] = stat.get(k, 0.0) + float((done.bool() & u.termination_manager.terminated & m).sum())
      stat[k + "_n"] = stat.get(k + "_n", 0.0) + float(m.sum())
    arr = st.arrived_now
    stat["arrived"] = stat.get("arrived", 0.0) + float(arr.sum())
  if a.teacher:
    if it % 10 == 0:
      f = lambda k: stat.get(k, 0.0) / max(1.0, stat.get(k + "_n", 0.0)) / u.step_dt * 60
      say(f"it {it} teachers | {it * a.steps * u.step_dt:.1f} s | climber leads {stat['climb_n'] / (stat['climb_n'] + stat['walk_n']):.2f} of the time | falls per robot and minute climb"
          f" {f('climb'):.2f} walk {f('walk'):.2f} | falls {stat['climb']:.0f} and {stat['walk']:.0f}, arrivals {stat['arrived']:.0f} | level {float(u.scene.terrain.terrain_levels.float().mean()):.2f}"
          f" | {(time.time() - t0) / it:.2f} s/it")
    continue
  with torch.no_grad():
    nv = critic(obs).squeeze(-1)
    adv, ret = torch.zeros_like(nv), []
    for k in reversed(range(a.steps)):
      nd = 1 - B["d"][k]
      adv = B["r"][k] + gamma * nv * nd - B["v"][k] + gamma * lam * nd * adv
      nv = B["v"][k]
      ret.insert(0, adv + nv)
  X, Y, K, R, L = (torch.cat(z) for z in (B["x"], B["y"], B["c"], ret, B["g"]))
  for _ in range(a.epochs):
    for idx in torch.randperm(len(X), device=dev).chunk(a.mb):
      d2 = (student({"actor": X[idx]}) - Y[idx]) ** 2
      e = d2[:, UP:].mean(-1)
      loss = e.mean() + 0.1 * d2[:, :UP].mean()
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(train, 1.0)
      opt.step()
      cl_ = ((critic({"critic": K[idx], "actor": X[idx]}).squeeze(-1) - R[idx]) ** 2).mean()
      copt.zero_grad()
      cl_.backward()
      torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
      copt.step()
      g = L[idx]
      for k, m in (("climb", g), ("walk", ~g)):
        if m.any():
          stat["e_" + k] = stat.get("e_" + k, 0.0) + float(e.detach()[m].mean())
          stat["k_" + k] = stat.get("k_" + k, 0.0) + 1
      stat["e_up"] = float(d2[:, :UP].detach().mean())
      stat["value"], stat["ret"] = float(cl_.detach()), float(R[idx].var())
  if it % 10 == 0 or it == 1:
    f = lambda k: stat.get(k, 0.0) / max(1.0, stat.get(k + "_n", 0.0)) / u.step_dt * 60
    say(f"it {it0 + it} beta {beta:.2f} | error (action units, rms) climb {math.sqrt(stat.get('e_climb', 0) / max(1, stat.get('k_climb', 0))):.3f} walk"
          f" {math.sqrt(stat.get('e_walk', 0) / max(1, stat.get('k_walk', 0))):.3f} upper body {math.sqrt(stat['e_up']):.3f} | falls per robot and minute climb {f('climb'):.2f} walk {f('walk'):.2f} | arrivals {stat['arrived']:.0f}"
          f" | value error {stat['value'] / max(1e-6, stat['ret']):.2f} of the variance | level {float(u.scene.terrain.terrain_levels.float().mean()):.2f} | {(time.time() - t0) / it:.2f} s/it")
    stat = {}
  if it % a.save == 0 or it == a.iters:
    runner.current_learning_iteration = it0 + it
    runner.save(str(log_dir / f"model_{it0 + it}.pt"), infos)
if a.teacher:
  say("pay per second                    climb     wait     walk")
  for i, t in sorted(enumerate(RM.active_terms + ["TOTAL"]), key=lambda z: float((pay["wait"] - pay["climb"] / max(1, stat["p_climb"]) * stat["p_wait"])[z[0]])):
    v = [float(pay[k][i]) / max(1.0, stat["p_" + k]) for k in ("climb", "wait", "walk")]
    if max(abs(z) for z in v) > 0.05:
      say(f"{t:30s} {v[0]:8.2f} {v[1]:8.2f} {v[2]:8.2f}")
if doc is not None:
  doc.finish(it0 + a.iters)
