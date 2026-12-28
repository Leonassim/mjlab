"""frontprice.py <checkpoint.pt> <out.pt> | frontprice.py sum <out.pt>...: what a robot earns per second while it treads in front of a 6.5 cm block, and while it goes over.
stuck: asked to go, no foot has been on the block, less than 5 cm gained in the last second. over: from 1 s before the first landing on the block to 3 s after, no fall. fell: the same when it falls. Right map, no push, training noise."""
import os, sys, tempfile
from dataclasses import asdict
import torch

if sys.argv[1] == "sum":
  D = [torch.load(p) for p in sys.argv[2:]]; n = D[0]["names"]; K = ("stuck", "over", "fell"); T = {k: sum(d["t"][k] for d in D) for k in K}; A = {k: sum(d["A"][k] for d in D) / max(1e-6, T[k]) for k in K}
  W = torch.cat([d["when"] for d in D]); print(f"FRONT robots {sum(d['n'] for d in D)}, on the block {len(W)}, fell within 3 s of it {int((W < 9).sum())}, after {' '.join(f'{x:.1f}' for x in sorted(W[W < 9].tolist()))} s | seconds stuck {T['stuck']:.0f}")
  f = next(j for j, x in enumerate(n) if "fall_cost" in x)
  print(f"FRONT {'all, cost of the fall left out':30s} " + "  ".join(f"{k} {A[k].sum() - A[k][f]:+7.2f}/s" for k in K))
  for j in sorted(range(len(n)), key=lambda j: float(A["over"][j] - A["stuck"][j])):
    if max(abs(A[k][j]) for k in K) > .5 and j != f: print(f"FRONT {n[j]:30s} " + "  ".join(f"{k} {A[k][j]:+7.2f}/s" for k in K))
  sys.exit()

HB = float(os.environ.get("FRONT_H", "0.065")); torch.set_num_threads(int(os.environ.get("THREADS", "1"))); N, T, SEED = int(os.environ.get("SMOKE_N", "48")), float(os.environ.get("SMOKE_T", "9")), int(os.environ.get("SEED", "0")); torch.manual_seed(SEED)
f = tempfile.mktemp(suffix="_lvl.pt"); torch.save({"lvl": torch.zeros(N, dtype=torch.long), "climb": torch.ones(N, dtype=torch.bool)}, f)
os.environ.update({f"RHPS1_STAIRS_{k}": v for k, v in dict(LVL_FILE=f, REPLAY_P="0", FRAC="1.0", OBST_FRAC="0", NSTEPS="1", PLATFORM="0.4", H=f"{HB},{HB}", ROWS="3", MODE_FIXED="1", CLIMB_FRAC="1", GAP=os.environ.get("FRONT_GAP", "0.3,0.5"),
                                                           WRONG_P="0", STAND_P="0", PAUSE_P="0", STAIR_PAUSE_P="0", EPISODE_S="60", APPROACH_RAMP="0").items()}); os.environ.update(RHPS1_PUSH_SCALE="0", RHPS1_PUSH_XY="0")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as S  # noqa: E402
K = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; cfg = load_env_cfg(K); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = N; cfg.seed = SEED
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0); r = load_runner_cls(K)(env, asdict(load_rl_cfg(K)), device="cpu"); r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu")
pol, u = r.get_inference_policy(device="cpu"), env.unwrapped; env.reset(); obs = env.get_observations(); st, rm, rob = u._stairs, u.reward_manager, u.scene["robot"].data
dt = u.step_dt; Q, X, H, F, R = [], [], [], [], []; L, G, Y = [], [], []
for i in range(int(T / dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=os.environ.get("STOCH", "1") == "1"))
  _, z, h = S._edge_cells(u); Q.append(rm._step_reward.clone()); X.append(rob.root_link_pos_w[:, :2].clone()); H.append(((h > 0.46 * HB) & (st.load > 60.0)).any(-1)); L.append(st.load.clone()); G.append((torch.where(_, z.amax((1, 2), keepdim=True).clamp(max=1e3) * 0 + torch.where(_, z, torch.full_like(z, -1e3)).amax(-1, keepdim=True) - z, torch.zeros_like(z)) > 0.46 * HB).sum(-1) / _.sum(-1).clamp(min=1)); Y.append(torch.where(_, z, torch.full_like(z, -1e3)).amax(-1) - z.amin((1, 2))[:, None] > 0.46 * HB); F.append(done.bool().clone()); R.append((st.arrived | st.paused).clone())
Q, X, H, F, R = map(torch.stack, (Q, X, H, F, R)); n = len(Q); s1 = int(1 / dt); K = ("stuck", "over", "fell"); A = {k: torch.zeros(Q.shape[2]) for k in K}; C = dict.fromkeys(K, 0.0); when = []
for e in range(N):
  end = int(F[:, e].float().argmax()) if F[:, e].any() else n - 1; k = int(H[: end + 1, e].float().argmax()) if H[: end + 1, e].any() else None; lim = end if k is None else max(0, k - s1)
  if k is not None:
    a, b = max(0, k - s1), min(end + 1, k + 3 * s1); bad = bool(F[end, e]) and end <= b; g = "fell" if bad else "over"; A[g] += Q[a:b, e].sum(0) * dt; C[g] += (b - a) * dt; when.append((end - k) * dt if bad else 9.0)
  for i in range(int(3 / dt), lim):
    if not R[i, e] and (X[i, e] - X[i - s1, e]).norm() < .05: A["stuck"] += Q[i, e] * dt; C["stuck"] += dt
torch.save(dict(names=list(rm._term_names), n=N, A=A, t=C, when=torch.tensor(when), load=torch.stack(L), void=torch.stack(G), top=torch.stack(Y), done=F, dt=dt), sys.argv[2]); print("saved, on the block", len(when), "of", N)
