"""liftprice.py <checkpoint.pt> <out.pt> | liftprice.py fit <out.pt>...: what does one more centimetre of lift cost or bring at the first foot over a 6.5 cm block?
The policy acts with its training noise, so the lift varies from robot to robot (stubs, toe under the edge by more than 1 cm, are left out of the slopes). For each robot: highest point of the first foot that goes over the edge, and what every reward gave from
the start of that swing to 1 s after its landing. fit: slope of each reward against the lift. Right map, no push. One process is one core: run several with SEED=k."""
import os, sys, tempfile
from dataclasses import asdict
import torch

if sys.argv[1] == "fit":
  D = [torch.load(p) for p in sys.argv[2:]]; names = D[0]["names"]; L, G, R, F = (torch.cat([d[k] for d in D]) for k in ("lift", "toe", "sum", "fell"))
  k = G > -1; print(f"LIFT stubs {int((~k).sum())}"); L, G, R, F = L[k], G[k], R[k], F[k]
  print(f"LIFT {len(L)} crossings, fell {int(F.sum())} | lift {L.mean():.1f} +- {L.std():.1f} cm, lowest gap of the toe {G.mean():+.1f} +- {G.std():.1f} cm")
  x = L - L.mean(); sxx = (x**2).sum(); rows = []
  for j, n in enumerate(names):
    y = R[:, j]; b = (x * (y - y.mean())).sum() / sxx; e = ((y - y.mean() - b * x) ** 2).sum().div(len(x) - 2).div(sxx).sqrt()
    if y.abs().max() > 0: rows.append((float(b), float(b / e.clamp(min=1e-9)), n, float(y.mean())))
  t = R.sum(1); b = (x * (t - t.mean())).sum() / sxx; print(f"LIFT all rewards: {b:+.2f} per cm (mean {t.mean():+.1f} over the window)")
  for b, z, n, m in sorted(rows):
    if abs(z) > 2 or abs(b) > 0.1: print(f"LIFT {n:28s} {b:+.3f} per cm  t {z:+.1f}  mean {m:+.2f}")
  sys.exit()

torch.set_num_threads(int(os.environ.get("THREADS", "1"))); N, T, SEED = int(os.environ.get("SMOKE_N", "48")), float(os.environ.get("SMOKE_T", "9")), int(os.environ.get("SEED", "0")); torch.manual_seed(SEED)
f = tempfile.mktemp(suffix="_lvl.pt"); torch.save({"lvl": torch.zeros(N, dtype=torch.long), "climb": torch.ones(N, dtype=torch.bool)}, f)
os.environ.update({f"RHPS1_STAIRS_{k}": v for k, v in dict(LVL_FILE=f, REPLAY_P="0", FRAC="1.0", OBST_FRAC="0", NSTEPS="1", PLATFORM="0.4", H="0.065,0.065", ROWS="3", MODE_FIXED="1", CLIMB_FRAC="1", GAP="0.3,0.5",
                                                           WRONG_P="0", STAND_P="0", PAUSE_P="0", STAIR_PAUSE_P="0", EPISODE_S="60", APPROACH_RAMP="0").items()}); os.environ["RHPS1_PUSH_SCALE"] = "0"
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as S  # noqa: E402
K = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; cfg = load_env_cfg(K); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.scene.num_envs = N; cfg.seed = SEED
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=12.0); r = load_runner_cls(K)(env, asdict(load_rl_cfg(K)), device="cpu"); r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu")
pol, u = r.get_inference_policy(device="cpu"), env.unwrapped; env.reset(); obs = env.get_observations(); st, rm, rob = u._stairs, u.reward_manager, u.scene["robot"].data
B = torch.arange(N); M = len(rm._term_names); run = torch.zeros(N, 2, M); up = torch.zeros(N, 2); gap = torch.full((N, 2), 9.0); over = torch.zeros(N, 2, dtype=torch.bool); ground = torch.zeros(N, 2)
state = torch.zeros(N, dtype=torch.long); foot = torch.zeros(N, dtype=torch.long); left = torch.zeros(N); lift, toe, tot, fell = torch.zeros(N), torch.zeros(N), torch.zeros(N, M), torch.zeros(N, dtype=torch.bool)
last_up, last_gap, last_run = up.clone(), gap.clone(), run.clone(); sole = torch.tensor([(0.1325, y, -0.10) for y in (-0.05, 0.05)])
for i in range(int(T / u.step_dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=os.environ.get("STOCH", "1") == "1"))
  done = done.bool(); rew = rm._step_reward * u.step_dt; p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  win, z, h = S._edge_cells(u); top = torch.where(win, z, torch.full_like(z, -1e3)).max(-1).values; air = st.load < 30.0
  w, v = q[..., None, :1].expand(N, 2, 2, 1), q[..., None, 1:].expand(N, 2, 2, 3); c = sole.expand(N, 2, 2, 3); a = 2 * torch.linalg.cross(v, c); tip = p[..., None, :] + c + w * a + torch.linalg.cross(v, a)
  scan = u.scene["stairs_scan"].data.hit_pos_w; near = lambda xy: scan[:, None, :, 2].expand(N, 2, -1).gather(-1, (scan[:, None, :, :2] - xy[:, :, None]).norm(dim=-1).argmin(-1, keepdim=True))[..., 0]
  edge = air & (top > ground + 0.03) & win.any(-1); past = edge & (near(tip.mean(2)[..., :2]) > top - 0.012) & (near(p[..., :2]) < top - 0.012)  # toe over the block, ankle not yet
  ground = torch.where(air, ground, h); run = torch.where(air[..., None], run + rew[:, None], torch.zeros_like(run)); up = torch.where(air, torch.maximum(up, h - ground), torch.zeros_like(up))
  gap = torch.where(past, torch.minimum(gap, tip[..., 2].min(-1).values - top), torch.where(air, gap, torch.full_like(gap, 9.0)))
  for j in (0, 1):  # landing of a foot on the block: the swing that just ended
    land = (state == 0) & over[:, j] & (st.load[:, j] > 60.0) & (h[:, j] - h[:, 1 - j] > 0.03)
    lift[land], toe[land], tot[land], left[land], state[land] = 100 * last_up[land, j], 100 * last_gap[land, j], last_run[land, j], 1.0, 1
  go = state == 1; tot[go] += rew[go]; left[go] -= u.step_dt; fell |= go & done; state[(go & (left <= 0)) | (go & done)] = 2; state[(state == 0) & done] = 3
  over = torch.where(air, over | edge, torch.zeros_like(over))
  last_up, last_gap = torch.where(air, up, last_up), torch.where(air, gap, last_gap); last_run = torch.where(air[..., None], run, last_run)
k = (state == 2) & (toe < 100); torch.save(dict(names=list(rm._term_names), lift=lift[k], toe=toe[k], sum=tot[k], fell=fell[k]), sys.argv[2]); print("saved", int(k.sum()), "of", N, "lost before", int((state == 3).sum()))
