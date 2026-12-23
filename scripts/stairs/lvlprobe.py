"""lvlprobe.py <run> <ckpt> <label>: free curriculum levels from LEVEL; every obstacle episode end with its level move. From obsmoke.py: obstacle fields only (RHPS1_STAIRS_OBST_FRAC), all tiles at LEVEL (CPU): falls,
distance from the spawn and the highest obstacle the scan saw. Checks the terrain and the teacher's zero-shot behaviour."""

import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
n, lvl = int(os.environ.get("SMOKE_N", "16")), int(os.environ.get("LEVEL", "10"))
f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.full((n,), lvl), "climb": torch.ones(n, dtype=torch.bool)}, f)
os.environ.update(
  RHPS1_STAIRS_LVL_FILE=f,
  RHPS1_STAIRS_REPLAY_P=os.environ.get("RHPS1_STAIRS_REPLAY_P", "0.2"),
  RHPS1_STAIRS_FRAC="1e-3",
  RHPS1_STAIRS_OBST_FRAC=os.environ.get("RHPS1_STAIRS_OBST_FRAC", "0.998"),
)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs = n
torch.manual_seed(int(os.environ.get("SEED", "0")))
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
fl, ep, dmax, hmax, ar = (
  torch.zeros(n),
  torch.zeros(n),
  torch.zeros(n),
  torch.zeros(n),
  torch.zeros(n),
)
from collections import Counter  # noqa: E402

c, lv, w = Counter(), [], {}
tt = u.scene.terrain.terrain_types
birth = torch.zeros(n, 2)
arr = torch.zeros(n, dtype=torch.bool)
T = int(float(os.environ.get("SMOKE_T", "100")) / u.step_dt)
for i in range(T):
  l0, ln, sd, rp = (
    st.lvl_cur.clone()
    if st.lvl_cur is not None
    else u.scene.terrain.terrain_levels.clone(),
    u.episode_length_buf.clone(),
    st.standing.clone(),
    st.replayed.clone(),
  )
  s_now = ((u.scene["robot"].data.root_link_pos_w[:, :2] - st.center) * st.u).sum(-1)
  with torch.no_grad():
    obs, _, done, _ = env.step(pol(obs))
  fell = u.termination_manager.terminated
  l1 = st.lvl_cur if st.lvl_cur is not None else u.scene.terrain.terrain_levels
  for e in (done.bool() & o).nonzero().flatten().tolist():
    row = w.setdefault(
      (int(tt[e]), int(u.scene.terrain.terrain_levels[e] if False else l0[e])),
      [0, 0, 0, []],
    )
    row[0] += int(arr[e])
    row[1] += int(fell[e])
    row[2] += 1
    if fell[e]:
      row[3].append((round(float(ln[e]) * u.step_dt, 1), round(float(s_now[e]), 1)))
    k = "fell" if fell[e] else "timeout"
    c[
      (
        k,
        "arrived" if arr[e] else "not",
        "standing" if sd[e] else "walk",
        "replay" if rp[e] else "-",
        int(l1[e] - l0[e]),
      )
    ] += 1
  arr = torch.where(done.bool(), torch.zeros_like(arr), arr | st.arrived_now)
  if i % 500 == 499:
    lv.append(round(l1[o].float().mean().item(), 2))
print(
  f"LVLPROBE {sys.argv[3]} start {lvl} obst {int(o.sum())}/{n} mean level every 10 s: {lv}"
)
for k, v in c.most_common():
  print("  END", *k, "x", v)
print("NGEOM", u.sim.mj_model.ngeom, "types used", sorted(set(tt[o].tolist())))
for k in sorted(w):
  v = w[k]
  print(
    f"  TILE col {k[0]} level {k[1]}: arrivals {v[0]} falls {v[1]} of {v[2]}; falls at (s, m to centre) {v[3][:8]}"
  )
