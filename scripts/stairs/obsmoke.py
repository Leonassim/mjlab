"""obsmoke.py <run> <ckpt> <label>: obstacle fields only (RHPS1_STAIRS_OBST_FRAC), all tiles at LEVEL (CPU): falls,
distance from the spawn and the highest obstacle the scan saw. Checks the terrain and the teacher's zero-shot behaviour."""
import os, sys, tempfile
from dataclasses import asdict
from pathlib import Path
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
n, lvl = int(os.environ.get("SMOKE_N", "16")), int(os.environ.get("LEVEL", "10"))
f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.full((n,), lvl), "climb": torch.ones(n, dtype=torch.bool)}, f)
os.environ.update(RHPS1_STAIRS_LVL_FILE=f, RHPS1_STAIRS_LVL_FREEZE="1", RHPS1_STAIRS_REPLAY_P="1e-9",
                  RHPS1_STAIRS_FRAC="1e-3", RHPS1_STAIRS_OBST_FRAC=os.environ.get("RHPS1_STAIRS_OBST_FRAC", "0.998"))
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
r.load(str(Path("logs/rsl_rl/rhps1_tracking") / sys.argv[1] / sys.argv[2]), load_cfg={"actor": True}, strict=True, map_location="cpu")
pol, u = r.get_inference_policy(device="cpu"), env.unwrapped
st = u._stairs
env.reset(); obs = env.get_observations()
o = st.obst.clone()
fl, ep, dmax, hmax, ar = torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n)
from mjlab.tasks.tracking.config.rhps1 import stairs as M  # noqa: E402
tl = []
for i in range(int(float(os.environ.get("SMOKE_T", "20")) / u.step_dt)):
  with torch.no_grad():
    obs, _, done, _ = env.step(pol(obs))
  ar += st.arrived_now.float(); ep += done.float(); fl += u.termination_manager.terminated.float()
  d = (u.scene["robot"].data.root_link_pos_w[:, :2] - st.xy0).norm(dim=-1); dmax = torch.maximum(dmax, d)
  ld = (st.load > 0.6 * M.BW) & o[:, None]
  if ld.any():
    wp, wr = M._foot_tilt(u); gp, gr, ok = M._sole_ground_tilt(u); m = ld & ok
    tl.append(torch.stack((wp[m], wr[m], gp[m], gr[m]), -1))
  if os.environ.get('TRACE') and i % 100 == 99:
    print(f'TRACE t {(i + 1) * u.step_dt:4.0f} s to goal', ' '.join(f'{v:5.2f}' for v in (((u.scene['robot'].data.root_link_pos_w[:, :2] - st.center) * st.u).sum(-1) - st.goal)[o].tolist()), '| fwd speed 2 s', ' '.join(f'{v:5.2f}' for v in ((prev - (u.scene['robot'].data.root_link_pos_w[:, :2] * st.u).sum(-1)) / 2.0)[o].tolist()))
  if i % 100 in (99,) or i == 0:
    prev = (u.scene['robot'].data.root_link_pos_w[:, :2] * st.u).sum(-1).clone()
  z = u.scene["stairs_scan"].data.hit_pos_w[..., 2]; hmax = torch.maximum(hmax, z.max(-1).values)
print(f"OBSMOKE {sys.argv[3]} level {lvl} obst envs {int(o.sum())}/{n} | arrivals {int(ar[o].sum())} falls {int(fl[o].sum())} episodes {int(ep[o].sum())} | "
      f"max dist from spawn med {dmax[o].median():.2f} m | highest scan hit med {hmax[o].median() * 100:.1f} max {hmax[o].max() * 100:.1f} cm")
print("EPLEN", u.max_episode_length_s)
t = torch.rad2deg(torch.cat(tl).abs()).quantile(torch.tensor([0.5, 0.9]), dim=0)
print(f"TILT loaded sole p50/p90 deg: horizontal pitch {t[0,0]:.1f}/{t[1,0]:.1f} roll {t[0,1]:.1f}/{t[1,1]:.1f} | ground pitch {t[0,2]:.1f}/{t[1,2]:.1f} roll {t[0,3]:.1f}/{t[1,3]:.1f}")
