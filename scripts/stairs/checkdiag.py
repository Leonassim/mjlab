"""checkdiag.py <run> <ckpt> <label>: does the footfall check of the map (RHPS1_STAIRS_WRONG_CHECK) end the errors? One kind of error for all the robots, on from the start (CPU).
Per kind: errors ended by a small or a large gap, and how many landings on a wrong level each robot made before."""
import os, sys, torch
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
os.environ.update(RHPS1_STAIRS_LVL_FREEZE="1", RHPS1_STAIRS_REPLAY_P="1e-9", RHPS1_STAIRS_FRAC="1e-3", RHPS1_STAIRS_OBST_FRAC="0.998", RHPS1_STAIRS_WRONG_P="1", RHPS1_STAIRS_WRONG_T="0.02", RHPS1_STAIRS_WRONG_BRIEF="0")
import tempfile
n, lvl = int(os.environ.get("SMOKE_N", "16")), int(os.environ.get("LEVEL", "3")); f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.full((n,), lvl), "climb": torch.ones(n, dtype=torch.bool)}, f); os.environ["RHPS1_STAIRS_LVL_FILE"] = f
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab.tasks.tracking.config.rhps1.stairs as S
T = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; cfg = load_env_cfg(T); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = n; torch.manual_seed(0)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=12.0); u = env.unwrapped; a = load_rl_cfg(T)
r = load_runner_cls(T)(env, asdict(a), device="cpu"); r.load(f"logs/rsl_rl/rhps1_tracking/{sys.argv[1]}/{sys.argv[2]}", load_cfg={"actor": True}, strict=True, map_location="cpu"); pol = r.get_inference_policy(device="cpu"); obs = env.get_observations()
l0 = torch.zeros(n, dtype=torch.bool); k0, life, ended, fell = u._scan_wrong["kind"].clone(), torch.zeros(n), [], 0
for _ in range(int(float(os.environ.get("SMOKE_T", "15")) / u.step_dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs))
  st = u._scan_wrong; life += u.step_dt; lost = st.get("lost", torch.zeros(n, dtype=torch.bool)); new = (st["kind"] != k0) | (lost & ~l0); reset = u.episode_length_buf <= 1
  ended += [(S.WRONG_KINDS[int(k0[i])], "stop" if lost[i] else S.WRONG_KINDS[int(st["kind"][i])], round(float(life[i]), 1)) for i in (new & ~reset).nonzero().flatten().tolist()]; fell += int((done.bool() & u.termination_manager.terminated).sum())
  life[reset] = 0; k0, l0 = st["kind"].clone(), lost.clone()
print("CHECKDIAG", sys.argv[3], "check", S.WRONG_CHECK, "small/large", [int(x) for x in torch.as_tensor(st.get("found", torch.zeros(2)))], "falls", fell, "| first ones (from, to, s):", ended[:14])
