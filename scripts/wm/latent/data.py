"""data.py <checkpoint .pt> <out.npz>: walks and falls of a policy in the training simulator, for a small memory network (fit.py) that must recover from
the robot's own sensors what it cannot measure. 50 Hz. x = the 126 body inputs of the policy, noise included, exactly as logged on the robot
(RL_currentObservation 0-125); targets = true base speed in the heading frame, true load of each foot, falls. Also Waiko's speed with a healthy left foot
sensor and with one stuck "on the ground", the fault of 2026-12-11. WM_N robots, WM_T steps, WM_SEED."""
import os, sys
from dataclasses import asdict
import numpy as np
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T, seed = int(os.environ.get("WM_N", "128")), int(os.environ.get("WM_T", "1200")), int(os.environ.get("WM_SEED", "0"))
torch.manual_seed(seed)
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs, cfg.seed = N, seed
raw = ManagerBasedRlEnv(cfg, device="cpu")
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": True}, map_location="cpu")
pol = runner.get_inference_policy(device="cpu")
raw.common_step_counter = 24 * int(runner.current_learning_iteration)
rob, st, tm = raw.scene["robot"], raw._stairs, raw.termination_manager
out = {k: [] for k in ("x", "v", "load", "fall", "new", "wok", "wbad", "force")}
wb = torch.zeros(N, 3); a = 1 - np.exp(-raw.step_dt / 0.08)

def heading(v):
  w, x, y, z = rob.data.root_link_quat_w.unbind(-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); c, s = torch.cos(yaw), torch.sin(yaw)
  return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)

obs = env.get_observations(); new = torch.ones(N, dtype=torch.bool)
for t in range(T):
  with torch.no_grad():
    fv = rob.data.body_link_lin_vel_w[:, st.foot_ids]
    on = torch.stack([torch.ones(N), (st.load[:, 1] > 85).float()], -1)  # the left foot always "in contact"
    bad = heading(rob.data.root_link_lin_vel_w - (fv * on[..., None]).sum(1) / on.sum(-1, keepdim=True)) * raw._waiko_scale
    wb = torch.where(new[:, None], bad, wb + a * (bad - wb))
    for k, v in (("x", obs["actor"][:, :126]), ("v", heading(rob.data.root_link_lin_vel_w)), ("load", st.load), ("new", new), ("wok", raw._waiko_v), ("wbad", wb),
                 ("force", raw.sim.data.xfrc_applied[:, :, :2].sum(1))): out[k].append(v.clone().numpy())
    obs, _, dones, _ = env.step(pol(obs))
    out["fall"].append((tm.terminated & tm.get_term("stairs_fall")).clone().numpy()); new = dones > 0
np.savez(sys.argv[2], **{k: np.stack(v).astype(np.float32 if v[0].dtype != bool else bool) for k, v in out.items()})
print("saved", sys.argv[2], "falls", int(np.stack(out["fall"]).sum()), "robot minutes", N * T * raw.step_dt / 60)
