import os, sys, math, torch, numpy as np
os.environ.setdefault("RHPS1_STAIRS", "1")
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.config.rhps1 import stairs as ST
from PIL import Image
TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
LV = int(os.environ.get("LV", "6")); OUT = sys.argv[1]
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.episode_length_s = 1e9; cfg.curriculum = {}; cfg.scene.num_envs = 1
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
cfg.scene.sensors = tuple(type(s)(**{**s.__dict__, "debug_vis": True}) if getattr(s, "name", "") == "stairs_scan" else s for s in cfg.scene.sensors)
v = cfg.viewer; v.width, v.height = 1600, 1000; v.distance = float(os.environ.get("DIST", "2.6"))
v.elevation = float(os.environ.get("ELEV", "-22")); v.azimuth = float(os.environ.get("AZ", "200"))
env = ManagerBasedRlEnv(cfg, device="cpu", render_mode="rgb_array")
u = env; st, terrain, robot = u._stairs, u.scene.terrain, u.scene["robot"]
col = cfg.commands["motion"].stairs_kinds.index("up")
terrain.terrain_levels[:] = LV; terrain.terrain_types[:] = col
terrain.env_origins[:] = terrain.terrain_origins[torch.tensor([LV]), torch.tensor([col])]
st.kind[:] = 1; st.is_stairs = st.kind > 0; st.pyr = st.is_stairs.clone()
st.tread[:] = cfg.commands["motion"].stairs_treads[col]; st.nsteps[:] = ST.NSTEPS; st.mode_climb[:] = True
u.reset()
uu = st.u[0].cpu(); f = -uu
span = ST.PLATFORM / 2 + (ST.NSTEPS - 1) * float(st.tread[0])
edge = st.center[0].cpu() + uu * span
xy = edge - f * (0.129 + float(os.environ.get("GAP", "0.25")))
root = robot.data.default_root_state.clone(); yaw = math.atan2(float(f[1]), float(f[0]))
root[0, :3] = torch.tensor([float(xy[0]), float(xy[1]), float(root[0, 2])])
root[0, 3:7] = torch.tensor([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]); root[0, 7:] = 0
robot.write_root_state_to_sim(root); robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_pos))
u.sim.forward()
act = u.action_manager.get_term("joint_pos")
a = torch.zeros(1, u.action_manager.total_action_dim)
for _ in range(3):
  u.step(a)
  robot.write_root_state_to_sim(root); robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_pos)); u.sim.forward()
u.scene.update(u.step_dt) if hasattr(u.scene, "update") else None
img = u.render(); Image.fromarray(img).save(OUT); print("saved", OUT, img.shape, "step h", float(u.scene.env_origins[0, 2]) / ST.NSTEPS)
