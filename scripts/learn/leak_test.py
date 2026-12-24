"""leak_test.py <checkpoint .pt> <label>: the same policy, noise free, on correct motors and on the motors it was trained with.
Until 2026-12-24 every reset of one robot advanced the motor state of ALL robots by one physics step (Entity._apply_actuator_controls after a reset);
with 4096 robots that is nearly every policy step. LEAK=1 reproduces it with few robots. Falls, leg shake (2-6 Hz) and landing speed."""
import os, sys
from dataclasses import asdict
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T, LEAK = int(os.environ.get("LP_N", "64")), int(os.environ.get("LP_T", "1000")), os.environ.get("LEAK", "0") == "1"
torch.manual_seed(5)
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs, cfg.seed = N, 5
if os.environ.get("LT_ITER"): cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = (int(x) for x in os.environ["LT_ITER"].split(","))  # solver effort
raw = ManagerBasedRlEnv(cfg, device="cpu")
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(sys.argv[1], load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": True}, map_location="cpu")
pol = runner.get_inference_policy(device="cpu")
raw.common_step_counter = 24 * int(runner.current_learning_iteration)
rob, st = raw.scene["robot"], raw._stairs
assert rob._warp_motors is not None, "RHPS1_WARP_ACT=1 needed"
legs = [i for i, n in enumerate(rob.joint_names) if any(k in n for k in ("CROTCH", "KNEE", "ANKLE"))]
obs = env.get_observations(); falls = 0; V, L, sp, ns = [], [], 0.0, 0
for t in range(T):
  with torch.no_grad():
    if LEAK: rob._warp_motors._launch_motors(0, rob._warp_motors.ctrl)  # the motors advance once more, nothing else does
    obs, rew, dones, ex = env.step(pol(obs))
  falls += int(raw.termination_manager.terminated.sum())
  V.append(rob.data.joint_vel[:, legs].clone()); L.append(st.v_land[st.land].clone())
  k = st.oseq & (st.ocmd != 0).any(-1) & (st.t_go > 2)
  c = st.ocmd; sc = torch.tensor([0.12, 0.12, 0.3]); sp += float((((st.ov * c / sc).sum(-1) / (c != 0).sum(-1).clamp(min=1))[k]).sum()); ns += int(k.sum())
from scipy.signal import butter, sosfiltfilt
v = torch.stack(V).numpy(); s = butter(2, (2, 6), "bandpass", fs=1 / raw.step_dt, output="sos")
shake = 57.3 * (sosfiltfilt(s, v, axis=0)[100:] ** 2).mean() ** 0.5
L = torch.cat(L)
print(f"LEAKTEST {sys.argv[2]:10s} {'motors as trained' if LEAK else 'correct motors   '} solver {cfg.sim.mujoco.iterations}/{cfg.sim.mujoco.ls_iterations} | falls {falls:3d} in {N} robots x {T * raw.step_dt:.0f} s | leg 2-6 Hz {shake:5.1f} deg/s | landing speed median {L.median():.2f} m/s ({len(L)} steps) | share of the commanded speed {sp / max(ns, 1):.2f}", flush=True)
