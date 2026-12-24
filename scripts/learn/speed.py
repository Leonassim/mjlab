"""speed.py [checkpoint .pt]: where the time of one policy step goes, on the GPU, with the exported recipe (stairs_env <recipe>.env first).
Two passes: free running (the real cost), then with a GPU sync around every part (their shares; the total is a little higher).
SP_N robots (4096), SP_T steps (100), SP_TASK, SP_DROP=prox,uppercol to time the step without the proximity sensors or the arms' and trunk's self-collision."""
import os, sys, time
from collections import defaultdict
from dataclasses import asdict
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = os.environ.get("SP_TASK", "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
N, T, dev = int(os.environ.get("SP_N", "4096")), int(os.environ.get("SP_T", "100")), os.environ.get("SP_DEV", "cuda:0")
drop = os.environ.get("SP_DROP", "").split(",")
cfg = load_env_cfg(TASK)
cfg.scene.num_envs = N
if "motion" in cfg.commands and hasattr(cfg.commands["motion"], "motion_file"):
  cfg.commands["motion"].motion_file = os.environ.get("MJLAB_MOTION_FILE", "docs/bwc_motion_v3.npz")
if "prox" in drop:
  bad = [s.name for s in cfg.scene.sensors if "proximity" in s.name]
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name not in bad)
  for k in bad: cfg.rewards.pop(k, None)
if "uppercol" in drop:  # self-collision between the legs only: the arms, trunk and head hulls collide with nothing
  import dataclasses
  from mjlab.asset_zoo.robots.RHPS1 import rhps1_constants as rc
  rob = cfg.scene.entities["robot"]; bits = {rc._RHPS1_FOOT_COLLISION_EXPR: 1, rc._RHPS1_LEG_LINK_COLLISION_EXPR: 2, r"^rhps1_collision_(?![LR]_(CROTCH_P|KNEE_P|ANKLE_R)_LINK).*$": 0}
  rob.collisions = tuple(dataclasses.replace(c, contype=bits, conaffinity=bits) for c in rob.collisions)
if os.environ.get("SP_ITER"): cfg.sim.mujoco.iterations = int(os.environ["SP_ITER"])
if os.environ.get("SP_LS"): cfg.sim.mujoco.ls_iterations = int(os.environ["SP_LS"])
if os.environ.get("SP_NCON"): cfg.sim.nconmax = int(os.environ["SP_NCON"])
if os.environ.get("SP_NJ"): cfg.sim.njmax = int(os.environ["SP_NJ"])
cuda = dev.startswith("cuda")
sync = torch.cuda.synchronize if cuda else (lambda: None)
raw = ManagerBasedRlEnv(cfg, device=dev)
env = RslRlVecEnvWrapper(raw, clip_actions=12.0)
alg = None
if len(sys.argv) > 1:
  runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device=dev)
  runner.load(sys.argv[1], load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True}, map_location=dev)
  alg = runner.alg
  raw.common_step_counter = 24 * int(runner.current_learning_iteration)
dim = sum(raw.action_manager.action_term_dim)
obs = env.get_observations()

def roll(n):
  global obs
  for _ in range(n):
    with torch.inference_mode():
      a = alg.act(obs) if alg else 0.5 * torch.randn(N, dim, device=dev)
      obs = env.step(a)[0]

roll(60); sync()
t0 = time.perf_counter(); roll(T); sync(); free = (time.perf_counter() - t0) / T
s0 = time.perf_counter()
for _ in range(50 * cfg.decimation): raw.sim.step()
sync(); phys = (time.perf_counter() - s0) / 50
with torch.inference_mode(): env.reset()
roll(20); sync()

acc, cnt = defaultdict(float), defaultdict(int)
def timed(name, f):
  def g(*a, **k):
    sync(); t = time.perf_counter(); r = f(*a, **k); sync(); acc[name] += time.perf_counter() - t; cnt[name] += 1
    return r
  return g
def patch(o, attr, name): setattr(o, attr, timed(name, getattr(o, attr)))
patch(raw.sim, "step", "physics"); patch(raw.sim, "forward", "forward"); patch(raw.sim, "sense", "height map rays")
patch(raw.scene, "write_data_to_sim", "motors"); patch(raw.scene, "update", "sensors (scene.update)")
patch(raw.action_manager, "process_action", "action in"); patch(raw.action_manager, "apply_action", "action apply")
patch(raw.termination_manager, "compute", "terminations"); patch(raw.reward_manager, "compute", "rewards")
patch(raw.command_manager, "compute", "commands"); patch(raw.observation_manager, "compute", "observations")
patch(raw.event_manager, "apply", "events"); patch(raw, "_reset_idx", "resets")
if alg: patch(alg, "act", "policy and critic")
t0 = time.perf_counter(); roll(T); sync(); tot = (time.perf_counter() - t0) / T
print(f"SPEED {os.environ.get('RHPS1_RECIPE', TASK).split('/')[-1]} N {N} drop {drop}: {1e3 * free:.1f} ms per policy step = {N / free:,.0f} steps/s; physics alone {1e3 * phys:.1f} ms ({cfg.decimation} x {1e3 * phys / cfg.decimation:.2f}); synced total {1e3 * tot:.1f}")
for k, v in sorted(acc.items(), key=lambda x: -x[1]): print(f"  {k:26s} {1e3 * v / T:7.2f} ms  {cnt[k] / T:5.1f} calls/step")
print(f"  {'the rest':26s} {1e3 * (tot - sum(acc.values()) / T):7.2f} ms")

rm = raw.reward_manager; ra = defaultdict(float)
for tc, n in zip(rm._term_cfgs, rm._term_names):
  def mk(f, n):
    def g(*a, **k):
      sync(); t = time.perf_counter(); r = f(*a, **k); sync(); ra[n] += time.perf_counter() - t
      return r
    return g
  tc.func = mk(tc.func, n)
roll(30)
print("  slowest rewards:", ", ".join(f"{n} {1e3 * v / 30:.2f}" for n, v in sorted(ra.items(), key=lambda x: -x[1])[:14]), "ms")
sa = defaultdict(float)
for n, s in raw.scene.sensors.items():
  def mk(f, n):
    def g(*a, **k):
      sync(); t = time.perf_counter(); r = f(*a, **k); sync(); sa[n] += time.perf_counter() - t
      return r
    return g
  s.update = mk(s.update, n)
roll(30)
print("  slowest sensors:", ", ".join(f"{n} {1e3 * v / 30:.2f}" for n, v in sorted(sa.items(), key=lambda x: -x[1])[:14]), "ms")
if cuda:
  f, tm = torch.cuda.mem_get_info(); print(f"  GPU memory {(tm - f) / 1e9:.1f} GB used of {tm / 1e9:.1f}, torch {torch.cuda.max_memory_allocated() / 1e9:.1f}")
m = raw.sim.mj_model; print(f"  model: nv {m.nv} nu {m.nu} ngeom {m.ngeom} nsensor {m.nsensor} | nconmax {cfg.sim.nconmax} njmax {cfg.sim.njmax} | solver iterations {cfg.sim.mujoco.iterations} ls {cfg.sim.mujoco.ls_iterations}")
