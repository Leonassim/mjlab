"""map_distill.py: DAgger from the exact-scan stairs teacher to a student that reads the camera height map.

Same network as the teacher (scan encoder + MLP, same observation normaliser, kept frozen), started from its weights:
the ONNX export and the controller slot (obs_format 12) do not change. With RHPS1_VIS=1 the actor's height_scan is the
onboard map; the teacher is fed the exact scan in its place and labels every step. Rollouts take the teacher's action
with probability beta (BETA0 -> 0 over --beta-iters), so the student learns on the states it reaches itself.
Why: PPO fine-tuning on the map (tVDS, tVDS2) learned to stop at the top of the stairs instead of going down.

  run through map_distill.sh (recipe + level file):
  python map_distill.py --teacher <ckpt.pt> --tag mdA [--envs 4096] [--iters 3000]
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("RHPS1_STAIRS", "1")
os.environ.setdefault("RHPS1_VIS", "1")

import torch  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as ST  # noqa: E402

TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True, help="teacher checkpoint (.pt), also the student's start")
ap.add_argument("--tag", required=True)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--steps", type=int, default=24, help="env steps per iteration")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--beta0", type=float, default=0.5)
ap.add_argument("--beta-iters", type=int, default=500)
ap.add_argument("--mb", type=int, default=4, help="minibatches per epoch")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--save", type=int, default=250)
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
dev = a.device

cfg = load_env_cfg(TASK)
cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"
cfg.scene.num_envs = a.envs
rl = load_rl_cfg(TASK)
rl.max_iterations = a.iters
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev), clip_actions=12.0)
runner = load_runner_cls(TASK)(env, asdict(rl), device=dev)
infos = runner.load(a.teacher, map_location=dev)
it0 = int(torch.load(a.teacher, map_location="cpu", weights_only=False)["iter"])
student = runner.alg.get_policy()
teacher = copy.deepcopy(student).eval()
for p in teacher.parameters():
  p.requires_grad_(False)
student.train()
params = [p for n, p in student.named_parameters() if "obs_normalizer" not in n and "distribution" not in n]
opt = torch.optim.Adam(params, lr=a.lr)

u = env.unwrapped
st = u._stairs
terms = list(u.observation_manager.active_terms["actor"])
dims = u.observation_manager.group_obs_term_dim["actor"]
i0 = sum(math.prod(d) for d in dims[: terms.index("height_scan")])
ns = math.prod(dims[terms.index("height_scan")])


def exact_scan() -> torch.Tensor:
  d = u.scene["stairs_scan"].data
  return (d.pos_w[:, None, 2] - d.hit_pos_w[..., 2] - ST.SCAN_OFFSET).clamp(-1, 1)


log_dir = Path("logs/rsl_rl/rhps1_tracking") / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{a.tag}"
log_dir.mkdir(parents=True, exist_ok=True)
doc = None
try:
  from mjlab.utils.training_doc import TrainingDoc

  doc = TrainingDoc(SimpleNamespace(env=cfg, agent=rl), log_dir)
  doc.start(Path(a.teacher))
except Exception as e:  # the sheet is a convenience, never a reason to stop
  print("training sheet off:", e)

print(f"map_distill {a.tag}: teacher {a.teacher} (iter {it0}), {a.envs} envs, scan {ns} at {i0}, log {log_dir}", flush=True)
obs = env.get_observations()
t0 = time.time()
for it in range(1, a.iters + 1):
  beta = a.beta0 * max(0.0, 1.0 - (it - 1) / max(1, a.beta_iters))
  buf_o, buf_a = [], []
  up_arr = dn_arr = falls = done_n = 0.0
  for _ in range(a.steps):
    o_s = obs.clone()
    o_t = obs.clone()
    o_t["actor"][:, i0:i0 + ns] = exact_scan()
    with torch.no_grad():
      act_t = teacher(o_t)
      act_s = student(o_s)
    buf_o.append(o_s)
    buf_a.append(act_t)
    use_t = (torch.rand(a.envs, 1, device=dev) < beta).float()
    obs, _, done, _ = env.step(use_t * act_t + (1 - use_t) * act_s)
    arr = st.arrived_now
    up_arr += float((arr & st.climb).sum())
    dn_arr += float((arr & ~st.climb).sum())
    falls += float(u.termination_manager.terminated.sum())
    done_n += float(done.sum())
  O = torch.cat([o["actor"] for o in buf_o])
  A = torch.cat(buf_a)
  idx_all = torch.randperm(len(O), device=dev)
  loss_sum = 0.0
  for _ in range(a.epochs):
    for idx in idx_all.chunk(a.mb):
      pred = student({"actor": O[idx]})
      loss = ((pred - A[idx]) ** 2).mean()
      opt.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(params, 1.0)
      opt.step()
      loss_sum += float(loss.detach())
  if it % 10 == 0 or it == 1:
    print(f"it {it0 + it} beta {beta:.2f} loss {loss_sum / (a.epochs * a.mb):.5f} up_arrivals {up_arr:.0f} down_arrivals {dn_arr:.0f}"
          f" falls {falls:.0f} episodes {done_n:.0f} | {(time.time() - t0) / it:.2f} s/it", flush=True)
  if it % a.save == 0 or it == a.iters:
    runner.current_learning_iteration = it0 + it
    runner.save(str(log_dir / f"model_{it0 + it}.pt"), infos)
if doc is not None:
  doc.finish(it0 + a.iters)
