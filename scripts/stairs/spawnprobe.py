"""Where a recipe puts its robots (no physics, 20 s): share per family, obstacle columns really used, sides and band of the spawns. To run on every recipe with obstacles:
a single column = one obstacle tile per level for all the robots (the vt family up to vt12).
  DS_IT=47006 GATE_ENV=scripts/stairs/recipe.env bash scripts/stairs/probe.sh spawnprobe.py
"""
import collections, os, torch
torch.set_num_threads(int(os.environ.get("THREADS", "3")))
import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs, cfg.seed = 512, 7
env = ManagerBasedRlEnv(cfg, device="cpu"); st = env._stairs; T = env.scene.terrain
f, g = st.obst & ~st.gable, st.gable
print(f"SPAWN stairs {(st.kind == 1).float().mean():.3f} fields {f.float().mean():.3f} slopes {g.float().mean():.3f}")
seen = {0: collections.Counter(), 1: collections.Counter()}; types = {0: set(), 1: set()}; lat = {0: [], 1: []}; dist = {0: [], 1: []}
for _ in range(4):
  env.reset()
  for i, m in enumerate((f, g)):
    u = st.u[m]; seen[i].update(tuple(x) for x in u.round().int().tolist()); types[i] |= set(T.terrain_types[m].tolist())
    d = st.xy0[m] - env.scene.env_origins[m][:, :2]; lat[i].append((d * torch.stack([-u[:, 1], u[:, 0]], 1)).sum(1)); dist[i].append((d * u).sum(1))
for i, n in enumerate(("fields", "slopes")):
  a, b = torch.cat(lat[i]), torch.cat(dist[i])
  if len(a): print("SPAWN", n, "columns", sorted(types[i]), "sides", dict(seen[i]), f"across {a.min():.2f}..{a.max():.2f} m, from the centre {b.min():.2f}..{b.max():.2f} m")
print("SPAWN geoms", env.sim.mj_model.ngeom)
