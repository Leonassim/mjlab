"""reward_conflicts.py <ckpt dir> <model.pt> <out.json>: score a policy under the CURRENT reward (the sourced env).

Pinned stair envs (BENCH_LEVELS x climb/descend x BENCH_PER) plus flat envs, deterministic, BENCH_T s, no resets.
Per env: outcome (arrived / stall / fall) and each term's return over the episode (weight x value x dt summed,
zero after a fall). Run it on many checkpoints, then `reward_conflicts.py --sum out*.json`: per cell, the mean
return of each outcome. A term that pays a stall more than an arrival works against the behaviour we want;
a stall total above the arrival total means freezing is optimal under that reward.
"""
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def summarize(files):
  rows = [r for f in files for r in json.load(open(f))["envs"]]
  names = json.load(open(files[0]))["names"]
  cells = sorted({(r["lv"], r["mode"]) for r in rows})
  for lv, mode in cells:
    g = {o: [r for r in rows if (r["lv"], r["mode"]) == (lv, mode) and r["out"] == o] for o in ("arrived", "stall", "fall")}
    if not g["arrived"]:
      print(f"== {mode} lvl {lv}: no arrival, " + ", ".join(f"{o} {len(v)}" for o, v in g.items()))
      continue
    M = {o: np.mean([r["ret"] for r in v], 0) if v else None for o, v in g.items()}
    T = {o: np.mean([r["tot"] for r in v]) if v else float("nan") for o, v in g.items()}
    flag = "  <-- FREEZING PAYS" if g["stall"] and T["stall"] > T["arrived"] else ""
    print(f"== {mode} lvl {lv}: " + ", ".join(f"{o} {len(v)} (total {T[o]:+.0f})" for o, v in g.items()) + flag)
    ref = M["stall"] if M["stall"] is not None else M["fall"]
    if ref is None:
      continue
    d = M["arrived"] - ref
    for i in np.argsort(d)[:8]:
      if d[i] < -1:
        print(f"   {names[i]:28s} arrived {M['arrived'][i]:+8.1f}  vs {'stall' if M['stall'] is not None else 'fall'} {ref[i]:+8.1f}  gap {d[i]:+8.1f}")
  fl = [r for r in rows if r["mode"] == "flat"]
  if fl:
    m = np.mean([r["ret"] for r in fl], 0)
    print(f"== flat ({len(fl)} envs, falls {sum(r['out'] == 'fall' for r in fl)}): largest costs " +
          ", ".join(f"{names[i]} {m[i]:+.0f}" for i in np.argsort(m)[:6]))


if sys.argv[1] == "--sum":
  summarize(sys.argv[2:])
  sys.exit()

import torch  # noqa: E402

os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as ST  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
ckdir, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
LEVELS = [int(x) for x in os.environ.get("BENCH_LEVELS", "3,5,9").split(",")]
PER = int(os.environ.get("BENCH_PER", "6"))
NFLAT = int(os.environ.get("BENCH_FLAT", "8"))
T = float(os.environ.get("BENCH_T", "16"))
torch.manual_seed(int(os.environ.get("BENCH_SEED", "0")))
cells = [(lv, c) for lv in LEVELS for c in (True, False)]
NST = len(cells) * PER
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.episode_length_s = 1e9
cfg.curriculum = {}
cfg.scene.num_envs = NST + NFLAT
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "stairs_fall")}
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u = env.unwrapped
st, terrain = u._stairs, u.scene.terrain
kinds = cfg.commands["motion"].stairs_kinds
col_st, col_flat = kinds.index("up"), kinds.index("flat")
lv = torch.tensor([c[0] for c in cells for _ in range(PER)] + [0] * NFLAT)
ty = torch.tensor([col_st] * NST + [col_flat] * NFLAT)
terrain.terrain_levels[:] = lv
terrain.terrain_types[:] = ty
terrain.env_origins[:] = terrain.terrain_origins[lv, ty]
st.kind = torch.where(ty == col_st, 1, 0)
st.is_stairs = st.kind > 0
st.pyr = st.is_stairs.clone()
st.tread = torch.where(st.is_stairs, torch.tensor(cfg.commands["motion"].stairs_treads)[ty], 0.0)
st.nsteps = torch.where(st.is_stairs, ST.NSTEPS, 0)
want = torch.tensor([c[1] for c in cells for _ in range(PER)] + [False] * NFLAT)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(str(Path(ckdir) / ck), load_cfg={"actor": True}, strict=True, map_location="cpu")
pol = runner.get_inference_policy(device="cpu")
st.mode_climb[:] = want  # MODE_FIXED recipes draw the mode from here
u.reset()
cmd = u.command_manager.get_term("motion")
for _ in range(30):
  bad = (st.is_stairs & (st.climb != want)).nonzero().flatten()
  if len(bad) == 0:
    break
  cmd._in_reset = True
  cmd._resample_command(bad)
  cmd._in_reset = False
u.sim.forward()
assert bool((st.climb[st.is_stairs] == want[st.is_stairs]).all()), "mode pin failed"
obs = env.get_observations()
rm = u.reward_manager
names = list(rm.active_terms)
ret = torch.zeros(u.num_envs, len(names))
alive = torch.ones(u.num_envs, dtype=torch.bool)
arrived = torch.zeros(u.num_envs, dtype=torch.bool)
for _ in range(int(T / u.step_dt)):
  with torch.no_grad():
    obs, _, _, _ = env.step(pol(obs))
  ret += rm.term_rewards.cpu() * alive[:, None]  # step reward (weight x value x dt), the step that falls included
  alive &= ~u.termination_manager.terminated.cpu()
  arrived |= st.arrived.cpu() & alive
never = (st.cmd_on.cpu() >= int(T / u.step_dt))  # standing envs: the command never came on
envs = []
for i in range(u.num_envs):
  o = "fall" if not alive[i] else ("arrived" if arrived[i] else ("told_to_stand" if bool(never[i]) else "stall"))
  mode = "flat" if i >= NST else ("climb" if want[i] else "descend")
  envs.append({"lv": int(lv[i]), "mode": mode, "out": o, "ret": ret[i].tolist(), "tot": float(ret[i].sum())})
json.dump({"ckpt": f"{ckdir}/{ck}", "names": names, "envs": envs}, open(out, "w"))
print(f"{ckdir}/{ck}: " + ", ".join(f"{m} {o} {sum(e['mode'] == m and e['out'] == o for e in envs)}"
                                    for m in ("climb", "descend") for o in ("arrived", "stall", "fall")))
