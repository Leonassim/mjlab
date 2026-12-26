"""mapattack.py <checkpoint.pt> <label>: does a wrong map make the robot fall? Called by mapattack.sh with the policy's own recipe.
GROUND=floor: no obstacle; GROUND=stairs: three steps of 6.5 cm up, as in training; GROUND=down: the same three, down; GROUND=block: 40 x 40 cm, 6.5 cm, the robot's. (One step before a wide platform: the
policies stop in front of it even with the right map, 4 to 17 % go up.) From a random moment on, the map read by the policy is wrong in one of the ways below,
at three strengths. The first seven are close to vs1's training, the others were never met. One line per kind: falls, crossings, stopped by a guard (one leg, motor limit)."""
import json, math, os, sys, tempfile
from dataclasses import asdict
import torch

DEV = os.environ.get("DEV", "cuda:0" if torch.cuda.is_available() else "cpu")
KINDS = {"right": (0,), "too low": (0.02, 0.04, 0.06), "too high": (0.02, 0.04, 0.06), "step seen too far": (0.03, 0.06, 0.09), "step seen too near": (0.03, 0.06, 0.09),
         "step not seen": (0,), "step drawn lower": (0.01, 0.02, 0.04), "step drawn higher": (0.01, 0.02, 0.04), "ghost block": (0.04, 0.07, 0.10), "ghost hole": (0.04, 0.07, 0.10),
         "tilted": (2, 4, 6), "turned": (15, 30, 45), "bumps": (0.02, 0.04, 0.06), "noise": (0.03, 0.06, 0.10), "shoe": (0.05, 0.10, 0.15), "wall": (0.2, 0.4, 0.6),
         "one side only": (0,), "frozen": (0,), "heights doubled": (1.5, 2.0, 3.0)}
CELLS = [(k, m) for k, ms in KINDS.items() for m in ms]
if "ONLY" in os.environ: CELLS = [c for c in CELLS if c[0] in os.environ["ONLY"].split(",")]
G = os.environ.get("GROUND", "stairs"); H = 0.001 if G == "floor" else 0.065; UP = G != "down"  # the same height at every level: the curriculum moves the robots between levels
N, T = int(os.environ.get("PER", "40")) * len(CELLS), float(os.environ.get("SECONDS_", "30"))
f = tempfile.mktemp(suffix="_lvl.pt")
torch.save({"lvl": torch.zeros(N, dtype=torch.long), "climb": torch.full((N,), UP)}, f)
os.environ.update({f"RHPS1_STAIRS_{k}": v for k, v in dict(LVL_FILE=f, REPLAY_P="0", FRAC="1.0", OBST_FRAC="0", NSTEPS="3" if G in ("stairs", "down") else "1", PLATFORM="0.4" if G == "block" else "1.6", H=f"{H},{H}", ROWS="3", MODE_FIXED="1", CLIMB_FRAC=str(int(UP)),
                                                           GAP="0.3,0.9", WRONG_P="1", STAND_P="0", PAUSE_P="0", STAIR_PAUSE_P="0", EPISODE_S="60", APPROACH_RAMP="0").items()})
os.environ["RHPS1_PUSH_SCALE"] = "0"
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.rhps1 import stairs as S
import mjlab.envs.mdp as mdp

torch.manual_seed(int(os.environ.get("SEED", "0")))
cell = torch.arange(N, device=DEV) % len(CELLS)
kind = [torch.tensor([c[0] == k for c in CELLS], device=DEV)[cell] for k in KINDS]
K = dict(zip(KINDS, kind)); mag = torch.tensor([float(c[1]) for c in CELLS], device=DEV)[cell]
U = torch.rand(N, 8, device=DEV) * 2 - 1
t0 = 1.0 + 4.0 * (U[:, 7] + 1) / 2  # s, start of the error
mem = {}


def attack(env, sensor_name, offset):
  h = mdp.height_scan(env, sensor_name, offset)
  d = env.scene[sensor_name].data
  nx = len(torch.arange(-S.SCAN_SIZE[0] / 2, S.SCAN_SIZE[0] / 2 + S.SCAN_RES * 0.5, S.SCAN_RES)); ny = h.shape[1] // nx
  x = (torch.arange(nx, device=DEV) * S.SCAN_RES - S.SCAN_SIZE[0] / 2 + S.SCAN_FWD)[None, None].expand(N, ny, nx).reshape(N, -1)
  y = (torch.arange(ny, device=DEV) * S.SCAN_RES - S.SCAN_SIZE[1] / 2)[None, :, None].expand(N, ny, nx).reshape(N, -1)
  on = env.episode_length_buf * env.step_dt >= t0
  if "on" not in mem: mem.update(on=torch.zeros(N, dtype=torch.bool, device=DEV), h=h.clone(), box=torch.zeros(N, 3, device=DEV))
  new = on & ~mem["on"]
  q, p = d.frame_quat_w[:, 0], d.frame_pos_w[:, 0]
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  mem["on"] = on.clone(); mem["h"][new] = h[new]; mem["box"][new] = torch.cat((p[:, :2], yaw[:, None]), -1)[new]
  b = mem["box"]; r = d.hit_pos_w[..., :2] - b[:, None, :2]; c, s = torch.cos(b[:, 2:]), torch.sin(b[:, 2:])
  gx, gy = c * r[..., 0] + s * r[..., 1], c * r[..., 1] - s * r[..., 0]  # cells in the frame the robot had when the error began

  def moved(dx, a=None):
    px, py = (x + dx[:, None], y) if a is None else (torch.cos(a)[:, None] * x - torch.sin(a)[:, None] * y, torch.sin(a)[:, None] * x + torch.cos(a)[:, None] * y)
    g = torch.stack(((px - S.SCAN_FWD) / (S.SCAN_SIZE[0] / 2), py / (S.SCAN_SIZE[1] / 2)), -1).view(N, ny, nx, 2)
    return torch.nn.functional.grid_sample(h.view(N, 1, ny, nx), g, mode="nearest", padding_mode="border", align_corners=True).view(N, -1)

  def box(near, length, lat, half):
    return (gx > near) & (gx < near + length) & ((gy - lat).abs() < half)

  z = {"right": h}
  m = mag[:, None]
  z["too low"], z["too high"] = h + m, h - m
  z["step seen too far"], z["step seen too near"] = moved(-mag), moved(mag)
  st = env._stairs; ank = env.scene["robot"].data.body_link_pos_w[:, st.foot_ids, 2]
  flat = (p[:, 2] - torch.where(st.load[:, 0] >= st.load[:, 1], ank[:, 0], ank[:, 1]) + 0.10 - offset)[:, None].expand_as(h)
  z["step not seen"] = flat
  up = torch.sign(flat - h) * ((flat - h).abs() > 0.012)  # the bench's low1 / low2: the floor stays right
  z["step drawn lower"], z["step drawn higher"] = h + m * up, h - m * up
  near = (0.3 + 0.15 * U[:, 0])[:, None]
  gb = box(near, (0.5 + 0.2 * U[:, 1])[:, None], (0.1 * U[:, 2])[:, None], 0.4)
  z["ghost block"], z["ghost hole"] = h - m * gb, h + m * gb
  z["tilted"] = h - torch.tan(torch.deg2rad(mag))[:, None] * x * torch.sign(U[:, 3])[:, None]
  z["turned"] = moved(None, torch.deg2rad(mag) * torch.sign(U[:, 3]))
  if "k" not in mem: mem.update(k=torch.randn(N, 16, 2, device=DEV) / 0.12, ph=torch.rand(N, 16, device=DEV) * 6.2832)
  w = torch.einsum("nrd,nmd->nrm", d.hit_pos_w[..., :2], mem["k"]) + mem["ph"][:, None]
  z["bumps"] = h + m * math.sqrt(2 / 16) * torch.cos(w).sum(-1)
  z["noise"] = h + m * torch.randn_like(h)
  z["shoe"] = h - m * box(near, 0.28, (0.11 * torch.sign(U[:, 4]))[:, None], 0.05)
  z["wall"] = h - m * box(near + 0.1, 0.3, 0.0, 0.3)
  z["one side only"] = torch.where(y * torch.sign(U[:, 4])[:, None] > 0, flat, h)
  z["frozen"] = mem["h"]
  z["heights doubled"] = flat + m * (h - flat)
  out = h.clone()
  for k, v in z.items(): out = torch.where((K[k] & on)[:, None], v, out)
  out = out.clamp(-1, 1); e = (out - h.clamp(-1, 1)).abs().mean(1) * on
  mem["err"] = torch.maximum(mem.get("err", e), e)
  if "alive" in mem: contact(env, d.hit_pos_w, h, out)
  return out


def contact(env, hit, h, out):
  """What the wrong map changes at the feet, whatever its cause. Worst values of each robot until it falls, in cm and share of the sole:
  early: ground higher than shown at a landing, against the other foot; late: lower; riser: ground higher than shown ahead of a moving foot (3 to 8 cm before the toe); support: part of the sole the map promised and that is missing."""
  st, rob = env._stairs, env.scene["robot"].data
  p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
  v = hit[:, None, :, :2] - p[:, :, None, :2]; c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
  fx, fy = c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0]
  sole, ahead = ((fx - 0.015).abs() < 0.12) & (fy.abs() < 0.07), (fx > 0.10) & (fx < 0.21) & (fy.abs() < 0.07)
  hi = lambda m, w: torch.where(w, -m[:, None], torch.full_like(fx, -1e3)).max(-1).values  # height of the highest cell, base as zero
  share = lambda m, w: (w & (-m[:, None] > hi(m, w)[..., None] - 0.012)).sum(-1) / w.sum(-1).clamp(min=1)
  ok = sole.any(-1).all(-1, keepdim=True) & mem["alive"][:, None]
  T, M = hi(h, sole), hi(out, sole)
  if "air" not in mem: mem.update(air=torch.zeros(N, 2, device=DEV), feel=torch.zeros(N, 4, device=DEV))
  land = (st.load > 60.0) & (mem["air"] > 0.08) & ok
  dz = 100 * ((T - M) - (T - M).flip(1)); sup = share(out, sole) - share(h, sole)
  swing = (st.load < 30.0) & (mem["air"] > 0.08) & ahead.any(-1) & ok & (rob.body_link_lin_vel_w[:, st.foot_ids, :2].norm(dim=-1) > 0.1)
  rise = 100 * ((hi(h, ahead) - T.flip(1)) - (hi(out, ahead) - M.flip(1)))
  z = torch.zeros_like(dz)
  now = torch.stack([torch.where(w, x, z).amax(1) for w, x in ((land, dz), (land, -dz), (swing, rise), (land, sup))], -1)
  mem["feel"] = torch.maximum(mem["feel"], now)
  mem["air"] = torch.where(st.load < 30.0, mem["air"] + env.step_dt, torch.zeros_like(mem["air"]))


T_ = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
cfg = load_env_cfg(T_); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = N
# On the built config: it keeps the functions it was made with, replacing S.wrong_scan changed nothing (results before 2026-12-25 17:00 are void).
cfg.observations["actor"].terms["height_scan"].func = S._edge_scan(attack) if S.EDGES else attack
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=DEV), clip_actions=12.0)
r = load_runner_cls(T_)(env, asdict(load_rl_cfg(T_)), device=DEV)
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location=DEV)
pol, u = r.get_inference_policy(device=DEV), env.unwrapped
env.reset(); mem.clear(); obs = env.get_observations(); st = u._stairs
live, fell, cross, other = (torch.full((N,), v, dtype=torch.bool, device=DEV) for v in (True, False, False, False))
mem["alive"] = live
for i in range(int(T / u.step_dt)):
  arr = st.arrived.clone()
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs))
  done = done.bool(); cross |= live & (arr | (st.arrived & ~done))
  tm = u.termination_manager; f_ = tm.get_term("stairs_fall") if "stairs_fall" in tm.active_terms else tm.terminated
  fell |= live & done & f_; other |= live & done & ~f_; live &= ~done; mem["alive"] = live
res, L = {}, f"{sys.argv[2]:10s} {G:5s}"
for k in KINDS:  # the wrong map must have reached the policy
  if K[k].any():
    x = 100 * float(mem["err"][K[k]].mean()); print(f"ATTACK {L} {k:18s} largest mean error of the map {x:.1f} cm")
    assert (x < 1e-3) == (k == "right"), f"{k}: the map of the policy is {'wrong' if k == 'right' else 'right'}"
for k, ms in KINDS.items():
  row = [[round(100 * float(x[K[k] & (mag == m)].float().mean())) for m in ms] for x in (fell, cross, other)] if K[k].any() else None
  if row is None: continue
  res[k] = row; one = lambda r: "/".join(f"{x:3d}" for x in r)
  print(f"ATTACK {L} {k:18s} {'/'.join(str(x) for x in ms):14s} fell {one(row[0]):11s} crossed {one(row[1]):11s} guard {one(row[2])}")
for t, ks in (("near vs1's training", list(KINDS)[1:10]), ("never met", list(KINDS)[10:])):
  v = [(x, k) for k in ks if k in res for x in res[k][0]]
  if v: print(f"ATTACK {L} kinds {t}: mean falls {sum(x for x, _ in v) / len(v):.1f} %, worst {max(v)}")
os.makedirs("logs/stairs_runs/mapattack", exist_ok=True)
torch.save(dict(kinds=list(KINDS), kind=torch.stack([K[k] for k in KINDS]).int().argmax(0).cpu(), mag=mag.cpu(), feel=mem["feel"].cpu(), err=mem["err"].cpu(), fell=fell.cpu(), cross=cross.cpu(), other=other.cpu()), f"logs/stairs_runs/mapattack/{sys.argv[2]}_{G}_s{os.environ.get('SEED', '0')}.pt")
json.dump(res, open(f"logs/stairs_runs/mapattack/{sys.argv[2]}_{G}_s{os.environ.get('SEED', '0')}.json", "w"))
