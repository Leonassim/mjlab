"""fielddiag.py <run> <ckpt> <label>: obstacle fields frozen at LEVEL (CPU): crossings, falls, and whether the last
second before a fall had a loaded sole across an edge, on a tilted plane, or on level ground."""

import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
n, lvl = int(os.environ.get("SMOKE_N", "16")), int(os.environ.get("LEVEL", "10"))
PYR = (
  os.environ.get("FAM") == "pyr"
)  # control: the staircase pyramids instead of the obstacle fields
f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.full((n,), lvl), "climb": torch.full((n,), os.environ.get("CLIMB", "1") == "1")}, f)
os.environ.update(
  RHPS1_STAIRS_LVL_FILE=f,
  RHPS1_STAIRS_LVL_FREEZE="1",
  RHPS1_STAIRS_REPLAY_P="1e-9",
  RHPS1_STAIRS_FRAC="0.998" if PYR else "1e-3",
  RHPS1_STAIRS_OBST_FRAC="0" if PYR else "0.998",
)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs = n
torch.manual_seed(int(os.environ.get("SEED", "0")))
cfg.scene.terrain.terrain_generator.seed = int(os.environ.get("SEED", "0"))  # None drew another terrain at each run (found 2026-12-26: earlier runs do not compare)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
r = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
r.load(
  str(Path("logs/rsl_rl/rhps1_tracking") / sys.argv[1] / sys.argv[2]),
  load_cfg={"actor": True},
  strict=True,
  map_location="cpu",
)
pol, u = r.get_inference_policy(device="cpu"), env.unwrapped
st = u._stairs
env.reset()
obs = env.get_observations()
o = st.obst.clone()

from mjlab.tasks.tracking.config.rhps1.stairs import _TRQ_LIM, _sole_ground_tilt  # noqa: E402

tm = u.termination_manager
o = st.pyr if PYR else st.obst & ~st.gable
EDGE, TILT = (
  torch.full((n,), 1e9),
  torch.full((n,), 1e9),
)  # s since a loaded sole was across an edge / on > 1.5 deg
load_s = edge_s = tilt_s = 0.0
steps_n, steps_up, DN = 0, 0, torch.ones(n, 2, dtype=torch.bool)
arr = torch.zeros(n, dtype=torch.bool)
end = {}
cause, kinds, when, came = {"edge": 0, "tilt": 0, "level": 0}, {}, [], []
# NOISE=x: x times the checkpoint's exploration std on the actions, held NOISE_HOLD policy steps (1 = white, as in training)
NZ, HOLD = float(os.environ.get("NOISE", "0")), int(os.environ.get("NOISE_HOLD", "1"))
if NZ > 0:
  sd_ = next(v for k, v in r.alg.actor.state_dict().items() if "std" in k and "normal" not in k)
  std = sd_.exp() if any("log_std" in k for k in r.alg.actor.state_dict()) else sd_
LIM = torch.tensor([next((v for g, v in _TRQ_LIM.items() if g in j), float("inf")) for j in u.scene["robot"].joint_names])
sat_n, all_n, noise = torch.zeros(len(LIM)), 0.0, 0.0
from mjlab.tasks.tracking.config.rhps1 import stairs as S  # noqa: E402
sw_, WSW = [0.0, 0.0], float(os.environ.get("RHPS1_STAIRS_W_EDGESW", "0"))
for it_ in range(int(float(os.environ.get("SMOKE_T", "33")) / u.step_dt)):
  sd, ln, cl = (st.standing.clone(), u.episode_length_buf.clone(), st.climb.clone())
  with torch.no_grad():
    act = pol(obs)
    if NZ > 0:
      noise = torch.randn_like(act) * std * NZ if it_ % HOLD == 0 else noise
      act = act + noise
    obs, _, done, _ = env.step(act)
  mv = o & ~st.standing
  rew_ = u.reward_manager._step_reward[mv].sum(0) + (rew_ if it_ else 0.0)
  if WSW:  # the two versions of the margin cost on the same walk
    was = S.EDGE_UP
    for i, S.EDGE_UP in enumerate((False, True)): sw_[i] += WSW * float(S.stairs_edge_swing(u)[mv].sum())
    S.EDGE_UP = was
  sat_n += (u.scene["robot"].data.qfrc_actuator.abs() >= 0.97 * LIM)[mv].float().sum(0)
  all_n += float(mv.sum())
  done, fell = done.bool(), tm.terminated
  for e in (done & o).nonzero().flatten().tolist():
    way = "up " if cl[e] else "down "
    if fell[e]:
      end[way + "fell"] = end.get(way + "fell", 0) + 1
      cause["edge" if EDGE[e] < 1.0 else "tilt" if TILT[e] < 1.0 else "level"] += 1
      when.append(round(float(ln[e]) * u.step_dt))
      for t in tm.active_terms:
        if tm.get_term(t)[e]:
          kinds[t] = kinds.get(t, 0) + 1
    else:
      k = way + ("standing" if sd[e] else "arrived" if arr[e] else "timeout")
      end[k] = end.get(k, 0) + 1
  dn = st.load > 60.0
  z = u.scene["robot"].data.body_link_pos_w[:, st.foot_ids, 2] - 0.10 - u.scene.terrain.env_origins[:, 2:3]
  new = dn & ~DN & o[:, None] & ~done[:, None]
  steps_n, steps_up, DN = steps_n + int(new.sum()), steps_up + int((new & (z > 0.012)).sum()), dn
  came += [round(float(x) * u.step_dt) for x in ln[st.arrived_now & o & ~done].tolist()]
  arr = torch.where(done, torch.zeros_like(arr), arr | st.arrived_now)
  gp, gr, ok = _sole_ground_tilt(u)
  on = (st.load > 0.3 * 57.64 * 9.81) & ~done[:, None] & o[:, None]
  ed, tl = on & ~ok, on & ok & ((gp.abs() > 0.026) | (gr.abs() > 0.026))
  load_s += float(on.sum()) * u.step_dt
  edge_s += float(ed.sum()) * u.step_dt
  tilt_s += float(tl.sum()) * u.step_dt
  EDGE = torch.where(ed.any(-1), 0.0, torch.where(done, 1e9, EDGE + u.step_dt))
  TILT = torch.where(tl.any(-1), 0.0, torch.where(done, 1e9, TILT + u.step_dt))
print(
  f"FIELDDIAG {sys.argv[3]} level {lvl} robots {int(o.sum())} ends {end} | last second before a fall {cause}"
)
print(
  f"  landings {steps_n}, on an obstacle {steps_up / max(steps_n, 1):.1%} | loaded sole {load_s:.0f} s: across an edge {edge_s / max(load_s, 1):.1%}, tilted {tilt_s / max(load_s, 1):.1%} | {kinds} | fall times {sorted(when)} | arrival times {sorted(came)}"
)
top = sorted(zip((sat_n / max(all_n, 1)).tolist(), u.scene["robot"].joint_names), reverse=True)[:6]
print("  joints at their torque limit, share of walking time:", ", ".join(f"{j} {p:.1%}" for p, j in top))
rt = sorted(zip((rew_ / max(all_n, 1)).tolist(), u.reward_manager.active_terms), key=lambda x: -abs(x[0]))
print("  rewards per second:", ", ".join(f"{k} {v:+.2f}" for v, k in rt[:14]), "|", ", ".join(f"{k} {v:+.2f}" for v, k in rt if "edge" in k))
if WSW: print(f"  margin in height, per second: everywhere {sw_[0] / max(all_n, 1):+.2f}, only where the ground rises {sw_[1] / max(all_n, 1):+.2f}")
