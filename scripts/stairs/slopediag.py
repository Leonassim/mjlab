"""slopediag.py <run> <ckpt> <label>: where and how it falls on slope tiles, reward per second by zone. From obsmoke.py: obstacle fields only (RHPS1_STAIRS_OBST_FRAC), all tiles at LEVEL (CPU): falls,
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
  RHPS1_STAIRS_LVL_FREEZE="1",
  RHPS1_STAIRS_REPLAY_P="1e-9",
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

rb, rm, tm = u.scene["robot"], u.reward_manager, u.termination_manager
names, Z = list(rm.active_terms), ["flat", "up", "down"]
R, T = torch.zeros(3, len(names)), torch.zeros(3)
nf, kinds, lean, vel = [0, 0, 0], {}, {z: [] for z in Z}, torch.zeros(3)


def state():
  p = ((rb.data.root_link_pos_w[:, :2] - st.center) * st.u).sum(
    -1
  )  # walks towards -u: 1.5 to 0 = up, 0 to -1.5 = down
  z = torch.where(p.abs() > 1.5, 0, torch.where(p > 0, 1, 2))
  h = torch.stack((rb.data.root_link_lin_vel_w[:, :2] * -st.u,), 0).sum(0).sum(-1)
  return z, rb.data.projected_gravity_b[:, :2].clone(), h


hist = []
for i in range(int(float(os.environ.get("SMOKE_T", "31")) / u.step_dt)):
  z, g, h = state()
  hist = (hist + [g])[-15:]
  with torch.no_grad():
    obs, _, done, _ = env.step(pol(obs))
  sr = rm._step_reward
  for k in range(3):
    m = o & (z == k) & ~done.bool()
    R[k] += sr[m].sum(0)
    T[k] += m.sum()
    vel[k] += h[m].sum()
  for e in (tm.terminated & o).nonzero().flatten().tolist():
    nf[z[e]] += 1
    lean[Z[z[e]]].append(hist[-1][e].tolist())
    for t in tm.active_terms:
      if tm.get_term(t)[e]:
        kinds[(Z[z[e]], t)] = kinds.get((Z[z[e]], t), 0) + 1
print(
  f"SLOPEDIAG {sys.argv[3]} level {lvl} seconds "
  + " ".join(f"{Z[k]} {T[k] * u.step_dt:.0f}" for k in range(3))
  + " | falls "
  + " ".join(f"{Z[k]} {nf[k]}" for k in range(3))
  + " | speed "
  + " ".join(f"{vel[k] / T[k].clamp(min=1):.3f}" for k in range(3))
)
print("KINDS", {f"{a}/{b}": c for (a, b), c in kinds.items()})
for k, v in lean.items():
  if v:
    t = torch.tensor(v)
    print(
      f"LEAN {k}: forward {int((t[:, 0] > 0.05).sum())} back {int((t[:, 0] < -0.05).sum())} left {int((t[:, 1] > 0.05).sum())} right {int((t[:, 1] < -0.05).sum())} of {len(v)}"
    )
rate = R / T.clamp(min=1)[:, None]
print("TOTAL per s", [round(x, 1) for x in rate.sum(-1).tolist()])
d = (rate[1:] - rate[0]).abs().max(0).values
for j in d.argsort(descending=True)[:16].tolist():
  print(
    f"TERM {names[j]:28s} flat {rate[0, j]:8.2f} up {rate[1, j]:8.2f} down {rate[2, j]:8.2f}"
  )
