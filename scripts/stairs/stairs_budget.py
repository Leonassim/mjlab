"""stairs_budget.py <run|ckpt dir> <ckpt> [label]: per-second reward budget on stairs vs flat tiles at one curriculum level.

LEVEL (default 2) is forced on every env, FRAC (default 0.5) splits stairs/flat tiles, pauses off, the task's own
commands. Each term's rate (weight x value per second) is averaged per env over T s from 1 s on, then over three
groups: stairs envs that climb (mean forward speed > 2 cm/s), stairs envs that stall, flat envs. A term that bills
the climbers much more than the stallers is what makes standing in front of the riser pay. Recipe env, CPU.
"""
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

LV = os.environ.get("LEVEL", "2")
os.environ.update({"RHPS1_STAIRS_INIT_LEVEL": LV, "RHPS1_STAIRS_LVL_MAX": LV, "RHPS1_STAIRS_LVL_FILE": "",
                   "RHPS1_STAIRS_FRAC": os.environ.get("FRAC", "0.5"), "RHPS1_STAIRS_PAUSE_P": "0",
                   "RHPS1_STAIRS_STAIR_PAUSE_P": "0", "RHPS1_STAIRS_STAND_P": "0",
                   "RHPS1_STAIRS_APPROACH_RAMP": "1000000000"})
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
N, T = int(os.environ.get("BENCH_N", "64")), float(os.environ.get("T", "16"))
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.episode_length_s = 1e9
cfg.curriculum = {}
cfg.scene.num_envs = N
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "stairs_fall")}
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u = env.unwrapped
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu")
runner.load(str(Path(sys.argv[1]) / sys.argv[2]), load_cfg={"actor": True}, strict=True, map_location="cpu")
pol = runner.alg.actor
u.reset()
obs = env.get_observations()
rm, dt, robot = u.reward_manager, u.step_dt, u.scene["robot"]
names = rm.active_terms
acc = torch.zeros(N, len(names))
vx = torch.zeros(N)
x0 = robot.data.root_link_pos_w[:, :2].cpu().clone()
dmax = torch.zeros(N)
fid = u._stairs.foot_ids
zmax = torch.zeros(N)
qdm = torch.zeros(N, len(robot.joint_names))
qd4 = torch.zeros(N, len(robot.joint_names))
alive = torch.ones(N, dtype=torch.bool)
n = 0
import collections, math
kn = [i for i, nm in enumerate(robot.joint_names) if "KNEE" in nm]
st = u._stairs
ring = collections.deque(maxlen=int(0.9 / dt))
traces = []
gxs = []
OVH = {True: [], False: []}  # sole past its edge at landings, cm, by st.climb
ab10 = torch.zeros(N, len(robot.joint_names))  # action units, policy order
ab12 = torch.zeros(N, len(robot.joint_names))
falls = []  # (t, travel, gravity_b x, y, foot-to-foot height) just before each first fall
for k in range(int(T / dt)):
  g_prev = robot.data.projected_gravity_b[:, :2].cpu().clone()
  d_prev = (robot.data.root_link_pos_w[:, :2].cpu() - x0).norm(dim=-1)
  fz_prev = robot.data.body_link_pos_w[:, fid, 2].cpu()
  fp = robot.data.body_link_pos_w[:, fid, 2].cpu() - u.scene.env_origins[:, None, 2].cpu()
  ring.append((robot.data.projected_gravity_b[:, 0].cpu().clone(), robot.data.joint_pos[:, kn].cpu().clone(),
               robot.data.qfrc_actuator[:, kn].cpu().clone(), st.load.cpu().clone(), fp,
               (robot.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]).cpu().clone()))
  with torch.no_grad():
    act = pol(obs)
    obs, _, _, _ = env.step(act)
  if k * dt >= 1.0:
    a = act.abs().cpu()
    ab10 += (a > 10).float()
    ab12 += (a > 12).float()
  new = alive & u.termination_manager.terminated.cpu()
  for i in new.nonzero().flatten().tolist():
    if len(traces) < int(os.environ.get("NSHOW", "6")):
      traces.append((i, bool(st.climb[i]), [tuple(x[i] for x in ring[-j]) for j in (int(0.8 / dt), int(0.4 / dt), int(0.1 / dt)) if j <= len(ring)]))
    falls.append((k * dt, float(d_prev[i]), float(g_prev[i, 0]), float(g_prev[i, 1]), float(fz_prev[i].max() - fz_prev[i].min())))
  alive &= ~u.termination_manager.terminated.cpu()
  if k * dt >= 1.0:
    acc += rm.term_rewards.cpu() / dt
    vx += robot.data.root_link_lin_vel_b[:, 0].cpu()
    dmax = torch.maximum(dmax, (robot.data.root_link_pos_w[:, :2].cpu() - x0).norm(dim=-1))
    fz = robot.data.body_link_pos_w[:, fid, 2].cpu()
    zmax = torch.maximum(zmax, (fz.max(1).values - fz.min(1).values))
    qd = robot.data.joint_vel.cpu().abs()
    qdm = torch.maximum(qdm, qd)
    qd4 += (qd > 4.0).float()
    gxs.append(robot.data.projected_gravity_b[:, 0].cpu().clone())
    from mjlab.tasks.tracking.config.rhps1.stairs import sole_overhang
    ov = sole_overhang(u).cpu(); la = st.land.cpu() & alive[:, None] & st.pyr.cpu()[:, None]
    for i, f in la.nonzero().tolist():
      OVH[bool(st.climb[i])].append(100 * float(ov[i, f]))
    n += 1
acc, vx = acc / n, vx / n
pyr = u._stairs.pyr.cpu().bool()
groups = {"stairs climb": pyr & alive & (vx > 0.02), "stairs stall": pyr & alive & (vx <= 0.02),
          "flat": ~pyr & alive}
lab = sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]
print(f"{lab} level {LV}: " + ", ".join(f"{g} {int(m.sum())}" for g, m in groups.items()) + f", falls {int((~alive).sum())}/{N}")
M = {g: acc[m].mean(0) if m.any() else torch.full((len(names),), float("nan")) for g, m in groups.items()}
order = np.argsort(-np.abs((M["stairs climb"] - M["stairs stall"]).nan_to_num().numpy()))
print(f"  {'term':28s} " + " ".join(f"{g:>13s}" for g in groups) + "   climb-stall  (per s)")
if os.environ.get("ALL") == "1":
  order = np.argsort(-np.nan_to_num(torch.stack(list(M.values())).abs().nan_to_num().max(0).values.numpy()))
for i in (order if os.environ.get("ALL") == "1" else order[:18]):
  print(f"  {names[i]:28s} " + " ".join(f"{M[g][i]:+13.2f}" for g in groups) + f"   {M['stairs climb'][i] - M['stairs stall'][i]:+9.2f}")
print("  " + " | ".join(f"{g}: travel {100 * dmax[m].mean():.0f} cm, max foot-to-foot height {100 * zmax[m].mean():.1f} cm" for g, m in groups.items() if m.any()))
print("  total".ljust(31) + " ".join(f"{M[g].sum():+13.2f}" for g in groups))
sm = pyr & alive
if sm.any():
  top = qdm[sm].max(0).values.argsort(descending=True)[:5]
  print("  stairs joint speed: " + ", ".join(f"{robot.joint_names[j]} max {qdm[sm][:, j].max():.1f} p90 {qdm[sm][:, j].quantile(0.9):.1f} >4 {100 * qd4[sm][:, j].mean() / n:.2f}%" for j in top))
ti = names.index("stairs_trunk") if "stairs_trunk" in names else None
if ti is not None:
  G = torch.stack(gxs, 1)  # N x steps, + = pelvis pitched forward
  print("  pelvis pitch deg (+fwd) p50/p95/max: " + " | ".join(
    f"{g} {M[g][ti]:+.2f}/s " + "/".join(f"{math.degrees(math.asin(float(v))):+.1f}" for v in (G[m].quantile(0.5), G[m].quantile(0.95), G[m].max()))
    for g, m in groups.items() if m.any()))
an = u.action_manager.get_term("joint_pos")._joint_names if hasattr(u.action_manager.get_term("joint_pos"), "_joint_names") else robot.joint_names
f10, f12 = ab10[sm].mean(0) / n, ab12[sm].mean(0) / n
top = f10.argsort(descending=True)[:10]
print(f"  action means past 10 / 12 units (stairs envs, all dims {100 * f10.mean():.0f} / {100 * f12.mean():.0f} %): " + ", ".join(f"{an[j]} {100 * f10[j]:.0f}/{100 * f12[j]:.0f}" for j in top))
for c, v in OVH.items():
  if v:
    a = np.array(v); print(f"  {'climb' if c else 'descend'} landings {len(a)}: sole past edge median {np.median(a):.1f} cm, p90 {np.quantile(a, .9):.1f}, > 3 cm {100 * (a > 3).mean():.0f} %")
for f in falls:
  print(f"  fall t {f[0]:4.1f} s travel {100 * f[1]:3.0f} cm gravity_b x {f[2]:+.2f} ({'forward' if f[2] > 0 else 'backward'}) y {f[3]:+.2f} feet dz {100 * f[4]:.1f} cm")
for i, cl, rows in traces:
  print(f"  == env {i} {'climb' if cl else 'descend'}: -0.8 / -0.4 / -0.1 s before the fall")
  for gx, q, tq, ld, fz, z in rows:
    print(f"     gx {gx:+.2f} z {z:.3f} | knee {math.degrees(q[0]):5.1f} {math.degrees(q[1]):5.1f} tq {tq[0]:+5.0f} {tq[1]:+5.0f} | load {ld[0]:.2f} {ld[1]:.2f} foot z {fz[0]:.3f} {fz[1]:.3f}")
