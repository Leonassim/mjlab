"""gru_probe.py: how precisely does the depth student's GRU state know the terrain height? (method B)

A frozen depth student (depth_student.DepthStudent) walks the stairs + flat training envs with deterministic actions
and its training image degradations. Its GRU state h is reset to zero with probability RESET_P per step (and at
episode ends), so every history length is covered. A probe MLP reads h and outputs, for each of the 325 cells of the
exact height scan, a mean and a log-variance (Gaussian NLL). Phase 1 trains the probe online, phase 2 freezes it and
measures, per zone (behind, under the feet, ahead 0-0.3 / 0.3-0.6 / 0.6-0.9 m):
  1. the error |z_pred - z_exact| against the number of policy steps since h was reset;
  2. the error against N, the number of camera frames since the reset in which the cell's ground point was seen:
     a depth_cam pixel (raw frame, WFOV cone, range) hits within 3.75 cm of it horizontally (2.5 cm bins dilated
     3 x 3) and that pixel's ray reaches the ground: its range with the robot's own geoms equals the terrain-only
     range within 3 cm (a second, terrain-only ray cast);
  3. the calibration: the fraction of |err| < sigma (68 % for a calibrated Gaussian).
The theory curve sigma_N = sqrt(sigma1^2 / N + sigma0^2) is fitted with sigma0 the RMS on the plateau (N >= 15)
and sigma1 from the RMS at N = 1.

  gru_probe.sh <student.pt> <out_dir> [label]   (env of the student's run, RHPS1_DEPTH=1, GPU, nice)
  PROBE_ENVS=256 PROBE_TRAIN=4000 PROBE_EVAL=4000 RESET_P=0.02
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from copy import deepcopy

os.environ.setdefault("RHPS1_STAIRS", "1")

import torch  # noqa: E402
from torch import nn  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.envs import mdp as envs_mdp  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import depth_student as D  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as ST  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
ck_path, out_dir = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(ck_path)
NENV = int(os.environ.get("PROBE_ENVS", "256"))
NTRAIN = int(os.environ.get("PROBE_TRAIN", "4000"))
NEVAL = int(os.environ.get("PROBE_EVAL", "4000"))
RESET_P = float(os.environ.get("RESET_P", "0.02"))
dev = os.environ.get("PROBE_DEV", "cuda:0")
torch.manual_seed(0)
assert D.DEPTH, "RHPS1_DEPTH=1 is required"
os.makedirs(out_dir, exist_ok=True)

cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
cfg.scene.num_envs = NENV
ground_cam = deepcopy(D.camera_sensor_cfg())
ground_cam.name, ground_cam.include_geom_groups = "depth_ground", (0,)
cfg.scene.sensors = cfg.scene.sensors + (ground_cam,)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev), clip_actions=12.0)
u = env.unwrapped
obs = env.get_observations()
n_scan = ST.scan_dim()
n_prop = obs["actor"].shape[-1] - n_scan

ck = torch.load(ck_path, map_location=dev)
m = D.DepthStudent(ck["n_prop"], ck["n_act"], torch.zeros(ck["n_prop"]), torch.ones(ck["n_prop"])).to(dev)
m.load_state_dict({k: v for k, v in ck["student"].items() if not k.startswith("scan_head")})
m.eval()
assert ck["n_prop"] == n_prop, (ck["n_prop"], n_prop)
G = m.gru_dim

robot = u.scene["robot"]
cam, gcam, scan = u.scene["depth_cam"], u.scene["depth_ground"], u.scene["stairs_scan"]
feet = [list(robot.body_names).index(k) for k in ("L_ANKLE_P_LINK", "R_ANKLE_P_LINK")]
r_off, r_dir = D.HeadDepthPatternCfg().generate_rays(None, dev)
cone = D._cone_mask(dev).flatten()

# World visibility grid per env, centred on the robot at the last h reset.
BIN, HALF = 0.025, 4.0
NB = int(2 * HALF / BIN)
seen = torch.zeros(NENV, NB, NB, dtype=torch.uint8, device=dev)
origin = torch.zeros(NENV, 2, device=dev)
k_since = torch.zeros(NENV, dtype=torch.long, device=dev)
h = torch.zeros(1, NENV, G, device=dev)


def reset_h(mask: torch.Tensor) -> None:
  global h
  if not bool(mask.any()):
    return
  h = h * (~mask).float()[None, :, None]
  k_since[mask] = 0
  seen[mask] = 0
  origin[mask] = robot.data.root_link_pos_w[mask, :2] - HALF


def bins(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """p [N, K, >=2] world -> flat bin index [N, K] and validity."""
  ij = ((p[..., :2] - origin[:, None]) / BIN).floor().long()
  ok = (ij >= 0).all(-1) & (ij < NB).all(-1)
  return ij[..., 0].clamp(0, NB - 1) * NB + ij[..., 1].clamp(0, NB - 1), ok


def mark_frame() -> None:
  """Add one to every bin (dilated 3 x 3) where a valid pixel's ray reaches the ground this frame."""
  d, dg = cam.data.distances, gcam.data.distances
  ok = (d >= D.RANGE[0]) & (d <= D.RANGE[1]) & cone[None] & ((d - dg).abs() < 0.03) & (dg > 0)
  q = cam.data.quat_w[:, None].expand(-1, d.shape[1], -1)
  p = cam.data.pos_w[:, None] + quat_apply(q, r_off[None] + r_dir[None] * d.clamp(min=0)[..., None])
  idx, inside = bins(p)
  hit = torch.zeros(NENV, NB * NB, device=dev)
  hit.scatter_(1, torch.where(ok & inside, idx, torch.zeros_like(idx)), (ok & inside).float())
  hit = torch.nn.functional.max_pool2d(hit.view(NENV, 1, NB, NB), 3, 1, 1).view(NENV, NB, NB)
  seen.add_((hit > 0).to(torch.uint8) * (seen < 255).to(torch.uint8))


def cells() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Exact scan [N, 325] m, N seen, zone (0 behind, 1 feet, 2-4 ahead), valid (hit and robot upright)."""
  z = envs_mdp.height_scan(u, "stairs_scan", ST.SCAN_OFFSET)
  g = scan.data.hit_pos_w
  # Rays that miss (distance < 0) read max_distance: no ground there, out of the target. So do fallen robots.
  upright = robot.data.projected_gravity_b[:, 2] < -0.8
  valid = (scan.data.distances >= 0) & upright[:, None]
  idx, inside = bins(g)
  n_seen = torch.where(inside, seen.view(NENV, -1).gather(1, idx).long(), torch.zeros_like(idx))
  base = robot.data.root_link_pos_w
  yaw = robot.data.heading_w
  dx, dy = g[..., 0] - base[:, None, 0], g[..., 1] - base[:, None, 1]
  lx = torch.cos(yaw)[:, None] * dx + torch.sin(yaw)[:, None] * dy
  fp = robot.data.body_link_pos_w[:, feet, :2]
  near_foot = ((g[:, :, None, :2] - fp[:, None]).norm(dim=-1) < 0.12).any(-1)
  zone = torch.where(lx < 0, 0, torch.where(lx < 0.3, 2, torch.where(lx < 0.6, 3, 4)))
  zone = torch.where(near_foot, 1, zone)
  return z, n_seen, zone, valid


ZONES = ["behind", "under feet", "ahead 0-0.3 m", "ahead 0.3-0.6 m", "ahead 0.6-0.9 m"]
K_EDGES = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150, 200, 300, 10**9]
NMAX = 40  # N bins 0..NMAX-1, last one is >= NMAX-1


class Probe(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.net = nn.Sequential(nn.Linear(G, 512), nn.ELU(), nn.Linear(512, 512), nn.ELU(), nn.Linear(512, 2 * n_scan))

  def forward(self, x):
    y = self.net(x)
    return y[..., :n_scan], y[..., n_scan:].clamp(-10, 4)


probe = Probe().to(dev)
opt = torch.optim.Adam(probe.parameters(), lr=3e-4)
ZS = 0.05  # target unit: 5 cm
BUF = 256
buf_h = torch.zeros(BUF, NENV, G, device=dev)
buf_z = torch.zeros(BUF, NENV, n_scan, device=dev)
buf_v = torch.zeros(BUF, NENV, n_scan, dtype=torch.bool, device=dev)
nbuf = 0
kb = torch.tensor(K_EDGES[1:], device=dev)
nk = len(K_EDGES) - 1
SPLITS = ("", "_stairs", "_flat")  # all envs, stair envs only, flat envs only (one json each)
accs = {sp: {k: torch.zeros(len(ZONES), nb, device=dev, dtype=torch.float64)
             for k, nb in (("k_n", nk), ("k_abs", nk), ("k_sq", nk), ("k_cal", nk), ("k_sig", nk),
                           ("n_n", NMAX), ("n_abs", NMAX), ("n_sq", NMAX), ("n_cal", NMAX), ("n_sig", NMAX))}
        for sp in SPLITS}
falls = 0
t0 = time.time()
for it in range(NTRAIN + NEVAL):
  train = it < NTRAIN
  if it == NTRAIN:
    probe.eval()
  reset_h(torch.rand(NENV, device=dev) < RESET_P)
  if u.common_step_counter % D.PERIOD == 0:
    mark_frame()
  img = obs["depth"]
  with torch.no_grad():
    a, h = m.step(obs["actor"][:, :n_prop], img, h)
    z, n_seen, zone, valid = cells()
    hz = h[0].clone()
  if train:
    buf_h[nbuf % BUF], buf_z[nbuf % BUF], buf_v[nbuf % BUF] = hz, z / ZS, valid
    nbuf += 1
    if nbuf >= 32:
      for _ in range(2):
        ti = torch.randint(0, min(nbuf, BUF), (4096,), device=dev)
        ei = torch.randint(0, NENV, (4096,), device=dev)
        mu, lv = probe(buf_h[ti, ei])
        vm = buf_v[ti, ei].float()
        nll = 0.5 * (lv + (buf_z[ti, ei] - mu) ** 2 * torch.exp(-lv))
        loss = (nll * vm).sum() / vm.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
    if it % 500 == 0:
      print(f"train {it}: nll {float(loss) if nbuf >= 32 else float('nan'):.3f} {time.time() - t0:.0f} s", flush=True)
  else:
    with torch.no_grad():
      mu, lv = probe(hz)
      err = (mu * ZS - z).abs()
      sig = torch.exp(0.5 * lv) * ZS
      kbin = torch.bucketize(k_since, kb, right=True).clamp(max=nk - 1)[:, None].expand(-1, n_scan)
      nbin = n_seen.clamp(max=NMAX - 1)
      stair = (u._stairs.kind > 0)[:, None]  # is_stairs also marks the flat RL envs (FLAT_RL)
      stair = stair.expand(-1, n_scan)
      for sp, sel in (("", valid), ("_stairs", valid & stair), ("_flat", valid & ~stair)):
        acc = accs[sp]
        vf = sel.flatten()
        for pre, b, nb in (("k", kbin, nk), ("n", nbin, NMAX)):
          flat = (zone * nb + b).flatten()[vf]
          for name, v in (("n", torch.ones_like(err)), ("abs", err), ("sq", err ** 2),
                          ("cal", (err < sig).float()), ("sig", sig)):
            acc[f"{pre}_{name}"].view(-1).index_add_(0, flat, v.flatten()[vf].double())
  obs, _, dones, _ = env.step(a)
  if "stairs_fall" in u.termination_manager.active_terms:
    falls += int(u.termination_manager.get_term("stairs_fall").sum())
  k_since += 1
  reset_h(dones.bool())

for sp in SPLITS:
  acc = accs[sp]
  res = {"label": label + sp, "student": ck_path, "envs": NENV, "train_steps": NTRAIN, "eval_steps": NEVAL,
         "reset_p": RESET_P, "falls": falls, "zones": ZONES, "k_edges": K_EDGES[:-1], "nmax": NMAX}
  for k, v in acc.items():
    res[k] = v.cpu().tolist()
  fits = {}
  for zi, zn in enumerate(ZONES):
    n = acc["n_n"][zi].cpu()
    rms = (acc["n_sq"][zi].cpu() / n.clamp(min=1)).sqrt()
    plateau = (torch.arange(NMAX) >= 15) & (n > 100)
    s0 = float((acc["n_sq"][zi].cpu()[plateau].sum() / n[plateau].sum()).sqrt()) if plateau.any() else float("nan")
    s1 = math.sqrt(max(float(rms[1]) ** 2 - s0 ** 2, 0.0)) if n[1] > 100 else float("nan")
    fits[zn] = {"sigma0_cm": 100 * s0, "sigma1_cm": 100 * s1}
  res["fits"] = fits
  with open(os.path.join(out_dir, f"gru_probe_{label}{sp}.json"), "w") as f:
    json.dump(res, f)
  print(f"GRUPROBE {label}: falls {falls}, {time.time() - t0:.0f} s, wrote {out_dir}/gru_probe_{label}{sp}.json")
