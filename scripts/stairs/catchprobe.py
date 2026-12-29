"""catchprobe.py <checkpoint.pt> <out.pt> | catchprobe.py sum <label> <out.pt>...: walking robots of the training env pushed every 3 s in a random direction (speed added: V, one per robot). Falls per 100 pushes by speed, by direction seen
from the carrying foot and by phase of the step; does the next landing come earlier than without a push; what each reward pays in the 1.5 s after a push that is caught, against the 1.5 s before it.
Deterministic policy, all costs at full share. Source the recipe through probe.sh. SMOKE_N robots, SMOKE_T seconds, V="0.3,0.4,0.5,0.6", CMD="0.2,0,0" keeps one command (else the training's)."""
import math, os, sys
from dataclasses import asdict
import torch

VS = [float(x) for x in os.environ.get("V", "0.3,0.4,0.5,0.6").split(",")]
if sys.argv[1] == "sum":
  LAB, D = sys.argv[2], [torch.load(p, weights_only=False) for p in sys.argv[3:]]; rows = [(round(x[0], 2), *x[1:]) for d in D for x in d["rows"]]; NM = D[0]["names"]; FC = NM.index("stairs_fall_cost")
  def med(x): return sorted(x)[len(x) // 2] if x else float("nan")

  tot = lambda s: f"{sum(x[3] < 9 for x in s)}/{len(s)} ({100 * sum(x[3] < 9 for x in s) / max(1, len(s)):.0f} %)"
  print(f"CATCH {LAB} falls per push: " + " | ".join(f"{v} m/s {tot([x for x in rows if x[0] == v])}" for v in VS))
  for v in VS: print(f"CATCH {LAB} {v} m/s by side: " + " | ".join(f"{s} {tot([x for x in rows if x[0] == v and x[1] == s])}" for s in ("front", "back", "out", "in", "side")))
  for lo, hi in ((0, .001), (.001, .2), (.2, .4), (.4, .6), (.6, 2)): print(f"CATCH {LAB} foot in the air for {lo:.1f}-{hi:.1f} s: " + tot([x for x in rows if lo <= x[9] < hi]))
  base = [x[6] for x in rows if x[6] < 9]; print(f"CATCH {LAB} s to the next landing, median: without a push {med(base):.2f} | " + " | ".join(f"{v} m/s held {med([x[4] for x in rows if x[0] == v and x[3] >= 9]):.2f}, then {med([x[5] - x[4] for x in rows if x[0] == v and x[3] >= 9 and x[5] < 9]):.2f}; fell {med([x[4] for x in rows if x[0] == v and x[3] < 9]):.2f}, fall at {med([x[3] for x in rows if x[0] == v and x[3] < 9]):.2f}" for v in VS))
  one = [x for x in rows if len(x) > 10 and x[2] != "both"]
  for nm, j in (("outer side", 10), ("toe", 11), ("heel", 12)):  # those whose capture point is further past this side than past the others
    w = [x for x in one if x[j] == max(x[10:13])]
    print(f"CATCH {LAB} one foot, capture point past the {nm}: " + " | ".join(f"{lo}..{hi} cm {tot([x for x in w if lo <= 100 * x[j] < hi])}" for lo, hi in ((-30, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 40))))
    k = [x for x in w if x[j] > 0.02 and x[3] >= 9]; f = [x for x in w if x[j] > 0.02 and x[3] < 9]
    print(f"CATCH {LAB} past the {nm} by more than 2 cm: caught {len(k)}, landings at {med([x[4] for x in k]):.2f} then {med([x[5] for x in k]):.2f} s; fell {len(f)}, landings at {med([x[4] for x in f]):.2f} then {med([x[5] for x in f]):.2f}, fall at {med([x[3] for x in f]):.2f} s")
  F = [x for x in rows if x[3] < 9]; print(f"CATCH {LAB} falls before the next landing {sum(x[4] > x[3] for x in F)}, after one {sum(x[4] <= x[3] < x[5] for x in F)}, after two or more {sum(x[5] <= x[3] for x in F)} of {len(F)}")
  c = [sum(d["n"][k] for d in D) for k in range(3)]; B, *A = (sum(d["pay"][k] for d in D) / max(1, c[k]) for k in range(3))
  print(f"PAY {LAB} per second: before {B.sum():+.1f} | caught, next foot down in less than 0.35 s ({c[1]}) {A[0].sum():+.1f} | later ({c[2]}) {A[1].sum():+.1f}")
  for j in sorted(range(len(NM)), key=lambda j: -max(abs(float(a[j] - B[j])) for a in A)):
    if max(abs(float(a[j] - B[j])) for a in A) > .5 and j != FC: print(f"PAY {NM[j]:26s} before {B[j]:+7.2f} | quick {A[0][j]:+7.2f} | later {A[1][j]:+7.2f}")
  sys.exit()

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
N, T = int(os.environ.get("SMOKE_N", "32")), float(os.environ.get("SMOKE_T", "30"))
torch.manual_seed(int(os.environ.get("SEED", "0")))
os.environ.update(RHPS1_PUSH_SCALE="0", RHPS1_PUSH_XY="0", RHPS1_LEAN_N="0", RHPS1_STAIRS_PUSH_START_P="0", RHPS1_STAIRS_STAND_P="0", RHPS1_STAIRS_EPISODE_S="60")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1.stairs import _com, _mark_push, _rotate  # noqa: E402

K = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"
cfg = load_env_cfg(K); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = N
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0)
r = load_runner_cls(K)(env, asdict(load_rl_cfg(K)), device="cpu"); r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu")
pol, u = r.get_inference_policy(device="cpu"), env.unwrapped
env.reset(); obs = env.get_observations(); st, rm, rob = u._stairs, u.reward_manager, u.scene["robot"]
dt, NM = u.step_dt, list(rm.active_terms); P, W = int(3 / dt), int(1.5 / dt)
V = torch.tensor(VS)[torch.arange(N) % len(VS)]; g = torch.Generator().manual_seed(1)
H = []  # per step: rewards, landings, who fell, who is asked to move
ev = []  # (step, robot, speed, direction from the carrying foot, phase, s since the last landing)
for i in range(int(T / dt)):
  u._auto_p = 1.0
  go = ~st.arrived & ~st.paused & (u.episode_length_buf >= st.cmd_on) & (u.episode_length_buf > 200)
  if i % P == P - 1 and i > 5 / dt and i + W < int(T / dt):
    q = rob.data.root_link_quat_w; yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    a = torch.rand(N, generator=g) * 2 * math.pi  # seen from the robot, 0 = front, 90 = left
    w = rob.data.root_link_vel_w.clone(); w[:, 0] += V * torch.cos(a + yaw) * go; w[:, 1] += V * torch.sin(a + yaw) * go
    # capture point just after the push, seen from each foot: past the outer side of the sole, past its toe, past its heel (m, negative = inside)
    c = _com(u); p, fq = rob.data.body_link_pos_w[:, st.foot_ids], rob.data.body_link_quat_w[:, st.foot_ids]
    cv = st.com_vel[:, :2] + torch.stack([V * torch.cos(a + yaw), V * torch.sin(a + yaw)], 1)
    cp = c[:, None, :2] + cv[:, None] * torch.sqrt((c[:, None, 2] - p[..., 2] + 0.10).clamp(min=0.3) / 9.81)[..., None] - p[..., :2]
    ax = [_rotate(fq, torch.tensor(k).expand_as(p))[..., :2] for k in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]; ax = [k / k.norm(dim=-1, keepdim=True) for k in ax]
    cf, co = (cp * ax[0]).sum(-1), (cp * ax[1]).sum(-1) * torch.tensor([1.0, -1.0])
    rob.write_root_link_velocity_to_sim(w); ids = go.nonzero().flatten(); _mark_push(u, ids)
    for e in ids.tolist():
      al, ar = float(st.air[e, 0]), float(st.air[e, 1]); d = math.degrees(float(a[e])) % 360
      ph = "both" if al <= 0 and ar <= 0 else ("L" if ar > 0 else "R")  # the foot that carries
      s = math.sin(math.radians(d)); side = "front" if d < 45 or d > 315 else "back" if 135 < d < 225 else "side" if ph == "both" else ("out" if (s > 0) == (ph == "L") else "in")
      m = 0 if ph != "R" else 1; ev.append((i, e, float(V[e]), side, ph, max(al, ar), float(co[e, m]) - 0.05, float(cf[e, m]) - 0.1325, -0.1025 - float(cf[e, m])))
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs))
  H.append((rm._step_reward.clone(), st.land.clone(), u.termination_manager.terminated.clone(), go))
R, L, F, G = (torch.stack([h[k] for h in H]) for k in range(4)); n = len(H)

def nextland(i, e, k=1):  # s to the k-th landing after step i
  t = (L[i:i + P, e].any(-1)).nonzero().flatten(); return float(t[k - 1]) * dt if len(t) >= k else 9.0

rows = []
for i, e, v, side, ph, air, *cap in ev:
  t = F[i:min(i + P, n), e].nonzero().flatten(); rows.append((v, side, ph, float(t[0]) * dt if len(t) else 9.0, nextland(i, e), nextland(i, e, 2), nextland(i - P // 2, e), i, e, air, *cap))
held = [x for x in rows if x[3] >= 9 and x[7] + W < n and x[7] >= W]
Z = lambda s: torch.stack(s).sum(0) if s else torch.zeros(len(NM))
quick, slow = [x for x in held if x[4] < 0.35], [x for x in held if x[4] >= 0.35]
torch.save(dict(rows=rows, names=NM, n=(len(held), len(quick), len(slow)), pay=[Z([R[x[7] - W:x[7], x[8]].mean(0) for x in held]), *(Z([R[x[7]:x[7] + W, x[8]].mean(0) for x in s]) for s in (quick, slow))]), sys.argv[2])
print(f"CATCHDONE {sys.argv[2]} pushes {len(rows)} falls {sum(x[3] < 9 for x in rows)}")
