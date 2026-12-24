"""motor_check.py: the Warp motors (RHPS1_WARP_ACT=1) against the PyTorch ones, physics step by physics step, from the same state each time.
Two copies of the environment with the exported recipe; everything of the first (joints, targets, motor states and parameters, delays) is copied into the
second before each of MC_T physics steps, then both compute their torques. Prints the largest differences. MC_N robots, MC_DEV device."""
import os
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
torch.set_num_threads(4)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

N, T, dev = int(os.environ.get("MC_N", "32")), int(os.environ.get("MC_T", "400")), os.environ.get("MC_DEV", "cpu")
def make(warp):
  os.environ["RHPS1_WARP_ACT"] = str(int(warp))
  cfg = load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
  cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
  cfg.scene.num_envs = N
  env = ManagerBasedRlEnv(cfg, device=dev); env.reset()
  return env, env.scene["robot"]
torch.manual_seed(1)
(ea, a), (eb, b) = make(False), make(True)
w = b._warp_motors
assert a._warp_motors is None and w is not None
print("motors:", {k: w.m.kind.numpy().tolist().count(i) for i, k in enumerate(("filter + PD", "spring", "drive", "cylinder"))}, "| pairs", w.pairs, "| delay slots", w.slots, "| dt", w.dt)

def lags(act):
  d = act._delay_buffer
  return d.buf._current_lags.view(N, d.g) if hasattr(d, "buf") else d._current_lags.view(N, 1)

def copy_state():
  eb.sim.data.qpos[:] = ea.sim.data.qpos[:]; eb.sim.data.qvel[:] = ea.sim.data.qvel[:]
  b.data.joint_pos_target[:] = a.data.joint_pos_target
  for x, y in zip(a._custom_actuators, b._custom_actuators):
    for k in w.SHARED:
      v = getattr(x, k, None)
      if v is not None: getattr(y, k)[:] = v
  for k in ("qm", "v", "integral", "scale"): getattr(b._rhps1_cyl, k)[:] = getattr(a._rhps1_cyl, k)
  w.lags.lag[:] = torch.cat([lags(x) for x in a._custom_actuators], 1).to(torch.int32)

act = torch.zeros(N, 30, device=dev); worst = {}; since = 0  # physics steps since the last reset: the two copies restart from different poses
def note(k, x, y):
  d = float((x - y).abs().max()); s = float(x.abs().max())
  if d > worst.get(k, (0, 0))[0] or k not in worst: worst[k] = (d, max(s, worst.get(k, (0, 0))[1]))
term = ea.action_manager.get_term(ea.action_manager.active_terms[0])
for t in range(T):
  if t % ea.cfg.decimation == 0: act = (0.7 * act + 1.5 * torch.randn_like(act)).clamp(-12, 12); ea.action_manager.process_action(act)
  ea.action_manager.apply_action(); copy_state()
  if t % 97 == 50:  # push some motors into their limits
    ea.sim.data.qvel[:, 6:] = ea.sim.data.qvel[:, 6:] + 6 * torch.randn(N, 30, device=dev); eb.sim.data.qvel[:] = ea.sim.data.qvel[:]
  a.write_data_to_sim(); b.write_data_to_sim()
  since += 1
  if since > w.slots + 1:
    note("torque (N.m)", ea.sim.data.ctrl[:].clone(), eb.sim.data.ctrl[:].clone())
    for x, y in zip(a._custom_actuators, b._custom_actuators):
      for k in ("_posture_q", "_posture_qd", "_lag_q", "_drive_qm", "_drive_int", "_drive_v"):
        if getattr(x, k, None) is not None: note(k, getattr(x, k), getattr(y, k))
    for k in ("qm", "v", "integral"): note("cylinder " + k, getattr(a._rhps1_cyl, k), getattr(b._rhps1_cyl, k))
    note("deflection (rad)", a._rhps1_deflection, b._rhps1_deflection); note("deflection speed", a._rhps1_deflection_rate, b._rhps1_deflection_rate)
  ea.sim.step(); ea.scene.update(dt=ea.physics_dt)
  if t % 60 == 59:
    since = 0
    for x in (ea, eb): x.reset(env_ids=torch.arange(0, N, 3, device=dev))
print(f"{'':20s} largest difference   largest value")
for k, (d, s) in worst.items(): print(f"{k:20s} {d:12.2e} {s:18.3f}")

copy_state(); before = {k: v.clone() for k, v in w.t.items() if k != "ring"}; q0 = b._rhps1_cyl.qm.clone(); c0 = eb.sim.data.ctrl[:].clone()
ids = torch.tensor([1, 3], device=dev); b.reset(ids); b.write_data_to_sim(env_ids=ids)
rest = torch.ones(N, dtype=torch.bool, device=dev); rest[ids] = False
same = all(torch.equal(before[k][rest], v[rest]) for k, v in w.t.items() if k != "ring") and torch.equal(q0[rest], b._rhps1_cyl.qm[rest]) and torch.equal(c0[rest], eb.sim.data.ctrl[:][rest])
print("reset of robots 1 and 3: the others untouched:", same, "| robots 1 and 3 hold their pose, largest torque", round(float(eb.sim.data.ctrl[:][ids].abs().max()), 2))
ok = worst["torque (N.m)"][0] < 0.02 and same
print("MOTOR CHECK", "OK" if ok else "FAILED")
