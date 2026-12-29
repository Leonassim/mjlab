"""The false wall left in the map by the robot's own knee (WRONG_SET=leg): how often it stands, how high, where, and how often the policy falls with it, against the same robots with the right map.
  GATE_ENV=scripts/stairs/vt15.env THREADS=4 bash scripts/stairs/probe.sh legwall_probe.py --onnx policy.onnx -- RHPS1_STAIRS_WRONG_P=0.5 RHPS1_STAIRS_WRONG_SET=leg
"""
import argparse
import numpy as np, onnxruntime as ort, torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.tracking.config.rhps1 import stairs as ST

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--envs", type=int, default=96)
ap.add_argument("--secs", type=float, default=20)
a = ap.parse_args()
TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
torch.manual_seed(7)
cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs, cfg.seed = a.envs, 7
load_rl_cfg(TASK)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
u, N, dt = env.unwrapped, a.envs, env.unwrapped.step_dt
so = ort.SessionOptions()
so.intra_op_num_threads = 2
ses = ort.InferenceSession(a.onnx, so)
inp = ses.get_inputs()[0]


def play(x):
  rows = [r[None] for r in x] if isinstance(inp.shape[0], int) else [x]
  return torch.from_numpy(np.concatenate([ses.run(None, {inp.name: r})[0] for r in rows]))


secs, falls, soon, stand = np.zeros(2), np.zeros(2, int), 0, 0.0  # right map, legs in the map
walls = []  # height above the lowest sole cm, distance from the pelvis cm, cells, duration s
def report(t):
  q = lambda j: "/".join(f"{x:.1f}" for x in np.percentile([w[j] for w in walls], (10, 50, 90))) if walls else "-"
  print(f"LEGWALL at {t:.0f} s: {len(walls)} walls, {60 * len(walls) / max(1, secs[1]):.0f} per robot and minute, one stands {100 * stand / max(1, secs[1]):.0f} % of the time | height {q(0)} cm, "
        f"{q(1)} cm from the pelvis, {q(2)} cells, {q(3)} s")
  print("  falls per robot and minute: " + ", ".join(f"{n} {60 * falls[i] / max(1, secs[i]):.2f} ({falls[i]} in {secs[i] / 60:.0f} min)" for i, n in enumerate(("right map", "legs in the map")))
        + f"; {soon} of the falls with the legs less than 1.5 s after a wall", flush=True)


before, since = torch.zeros(N, 2, dtype=torch.bool), torch.full((N,), 99.0)
obs = env.get_observations()
leg = u._scan_wrong["kind"] == ST.LEG
for n in range(1, int(a.secs / dt) + 1):
  obs, _, done, _ = env.step(play(obs["actor"].float().numpy()))
  dead = done.bool() & u.termination_manager.terminated
  for i, m in enumerate((~leg, leg)):  # the kind is drawn again at the reset: a fall belongs to the episode that ends
    secs[i] += float(m.sum()) * dt
    falls[i] += int((dead & m).sum())
  soon += int((dead & leg & (since < 1.5)).sum())
  leg = u._scan_wrong["kind"] == ST.LEG
  if "leg" not in u._scan_wrong:
    continue
  w, rob = u._scan_wrong["leg"], u.scene["robot"].data
  on = leg[:, None] & (w[..., 5] > 0)
  sole = rob.body_link_pos_w[:, u._stairs.foot_ids, 2].amin(1) + ST._SOLE_PTS[0][2]
  for e, k in (on & ~before).nonzero().tolist():
    x, y, hl, hw, top, left = w[e, k].tolist()
    walls.append((100 * (top - float(sole[e])), 100 * float((w[e, k, :2] - rob.root_link_pos_w[e, :2]).norm()), 4 * hl * hw / ST.SCAN_RES**2, left))
  before, since = on, torch.where(on.any(-1), 0.0, since + dt)
  stand += float(on.any(-1).sum()) * dt
  if n % round(4 / dt) == 0:
    report(n * dt)
