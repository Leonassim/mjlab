"""visdef.py <run> <ckpt> <label>: arrivals and falls of climbs and descents on the camera map, all stairs at LEVEL (CPU).
Compare camera defects by overriding RHPS1_VIS_* (probe.sh ... -- VAR=VAL). SMOKE_N robots, SMOKE_T seconds."""
import os, sys, tempfile
from dataclasses import asdict
from pathlib import Path
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
n, lvl = int(os.environ.get("SMOKE_N", "32")), int(os.environ.get("LEVEL", "6"))
f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.full((n,), lvl), "climb": torch.arange(n) % 2 == 0}, f)
os.environ.update(RHPS1_STAIRS_LVL_FILE=f, RHPS1_STAIRS_LVL_FREEZE="1", RHPS1_STAIRS_MODE_FIXED="1", RHPS1_STAIRS_REPLAY_P="1e-9",
                  RHPS1_STAIRS_FRAC="1.0")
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
up = st.mode_climb.clone()
a, fl, ep = torch.zeros(n), torch.zeros(n), torch.zeros(n)
for i in range(int(float(os.environ.get("SMOKE_T", "36")) / u.step_dt)):
  with torch.no_grad():
    obs, _, done, _ = env.step(pol(obs))
  a += st.arrived_now.float(); ep += done.float(); fl += u.termination_manager.terminated.float()
o = lambda m: f"arrivals {int(a[m].sum())} falls {int(fl[m].sum())} episodes {int(ep[m].sum())} robots {int(m.sum())}"
print(f"VISDEF {sys.argv[3]} level {float(u.scene.terrain.terrain_levels.float().mean()):.1f} | UP {o(up)} | DOWN {o(~up)}")
