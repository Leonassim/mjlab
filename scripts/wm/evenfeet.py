"""evenfeet.py <run> <ckpt> <label>: standing robots whose joints carry small angle errors (as in training): how unevenly do the two feet carry them,
and can the policy know it (gap between the centres of pressure predicted from its own noisy observations, on robots held out)? CPU, flat ground.
  One process is one core: run several with SEED=k OUT=part_k.pt, then evenfeet.py fit <label> part_*.pt"""
import os, sys
from dataclasses import asdict
from pathlib import Path
import torch
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
os.environ.setdefault("RHPS1_STAIRS", "1")
def fit(parts, label):
  D = [torch.load(p) for p in parts]; off = [sum(len(d["fell"]) for d in D[:i]) for i in range(len(D))]; N = sum(len(d["fell"]) for d in D)
  X, Y, fell, B = (torch.cat([d[k] for d in D]) for k in ("X", "Y", "fell", "B")); E = torch.cat([d["E"] for d in D]); I = torch.cat([d["I"] + o for d, o in zip(D, off)]); names = D[0]["names"]
  one = torch.zeros(N).index_add_(0, I, torch.ones(len(I)))
  per = torch.zeros(N, 3).index_add_(0, I, Y)[one > 0] / one[one > 0, None]
  print(f"EVEN {label}: robots {int((one > 0).sum())} of {N}, samples {len(I)}, fell {int(fell.sum())}, obs {X.shape[1]} | rms per robot: gap fore-aft {per[:, 0].pow(2).mean().sqrt():.1f} cm, lateral {per[:, 1].pow(2).mean().sqrt():.1f} cm, load {per[:, 2].pow(2).mean().sqrt():.0f} % of the weight")
  tr = I % 4 != 0; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4; Z = torch.cat(((X - mu) / sd, torch.ones(len(X), 1)), 1).double(); Yd = Y.double()
  for lam in (30.0, 300.0, 3000.0):
    W = torch.linalg.solve(Z[tr].T @ Z[tr] + lam * torch.eye(Z.shape[1], dtype=torch.float64), Z[tr].T @ Yd[tr]); r = (Yd[~tr] - Z[~tr] @ W).pow(2).mean(0); v = (Yd[~tr] - Yd[tr].mean(0)).pow(2).mean(0)
    print(f"EVEN {label}: linear guess from the observations, robots held out, ridge {lam:.0f}: share explained fore-aft {1 - r[0] / v[0]:.2f}, lateral {1 - r[1] / v[1]:.2f}, load {1 - r[2] / v[2]:.2f}")
  leg = [j for j, n in enumerate(D[0]["act"]) if any(a in n for a in ("CROTCH", "KNEE", "ANKLE"))]
  for lab, sig in (("no noise", 0.0), ("training noise, 10 instants", 0.01 / 3**0.5 / 10**0.5), ("training noise, 1 instant", 0.01 / 3**0.5)):
    F = torch.cat((E[:, leg] + sig * torch.randn(len(E), len(leg)), torch.ones(len(E), 1)), 1).double(); sse = torch.zeros(3); sst = torch.zeros(3)
    for f in range(6):  # robots held out by sixths
      a, b = I % 6 != f, I % 6 == f; W = torch.linalg.lstsq(F[a], Yd[a]).solution; sse += (Yd[b] - F[b] @ W).pow(2).sum(0); sst += (Yd[b] - Yd[a].mean(0)).pow(2).sum(0)
    r = 1 - sse / sst; print(f"EVEN {label}: guess from the effort of the {len(leg)} leg joints ({lab}): share explained fore-aft {r[0]:.2f}, lateral {r[1]:.2f}, load {r[2]:.2f}")
  L = [j for j, n in enumerate(names) if any(a in n for a in ("CROTCH", "KNEE", "ANKLE"))]
  P = torch.rad2deg(B[one > 0][:, L]); A = torch.cat((P, torch.ones(len(P), 1)), 1); s = torch.linalg.lstsq(A, per).solution; e = 1 - (per - A @ s).pow(2).mean(0) / per.var(0)
  print(f"EVEN {label}: angle errors explain fore-aft {e[0]:.2f}, lateral {e[1]:.2f}, load {e[2]:.2f} | cm of gap per degree:", " ".join(f"{names[j]}={s[i, 0]:+.1f}" for i, j in enumerate(L) if "_P" in names[j] and "ROLL" not in names[j]))


if sys.argv[1] == "fit": fit(sys.argv[3:], sys.argv[2]); sys.exit()
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from mjlab.tasks.tracking.config.rhps1 import stairs as ST  # noqa: E402
TASK = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; run, ck, label = sys.argv[1:4]; SEED = int(os.environ.get("SEED", "0"))
N, T = int(os.environ.get("SMOKE_N", "64")), float(os.environ.get("SMOKE_T", "4")); torch.manual_seed(SEED)
cfg = load_env_cfg(TASK); cfg.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; cfg.episode_length_s = 1e9; cfg.curriculum = {}; cfg.scene.num_envs = N; cfg.seed = SEED
cfg.events.pop("push_robot", None); cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("time_out", "stairs_fall")}
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu")); u = env.unwrapped; st = u._stairs; ter = u.scene.terrain
kinds = cfg.commands["motion"].stairs_kinds; ty = torch.full((N,), kinds.index("flat"))
ter.terrain_levels[:] = 0; ter.terrain_types[:] = ty; ter.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ty]; st.kind[:] = 0; st.is_stairs[:] = False; st.tread[:] = 0; st.nsteps[:] = 0
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cpu"); runner.load(str(Path("logs/rsl_rl/rhps1_tracking") / run / ck), load_cfg={"actor": True}, strict=True, map_location="cpu")
pol = runner.get_inference_policy(device="cpu"); u.reset(); st.cmd_on[:] = 10**6; obs = env.get_observations()
quiet = torch.zeros(N); H = []; am = u.action_manager; at = am.get_term(am.active_terms[0]); rob = u.scene["robot"]
X, Y, I, E, fell = [], [], [], [], torch.zeros(N, dtype=torch.bool)
for i in range(int(T / u.step_dt)):
  with torch.no_grad(): obs, _, _, _ = env.step(pol(obs))
  H = (H + [at._processed_actions - rob.data.joint_pos[:, at._target_ids] - rob.data.encoder_bias[:, at._target_ids]])[-10:]  # asked angle minus measured angle: the effort
  rx, ry, load = ST._cop(u); fell |= u.termination_manager.terminated
  on = ST._still(u) & (load > 0.15 * ST.BW).all(-1) & (u.episode_length_buf > 10); quiet = torch.where(on, quiet + u.step_dt, torch.zeros(N))
  k = ((quiet >= 1.0) & (i % 5 == 0)).nonzero().flatten()
  if len(k):
    E.append(torch.stack(H).mean(0)[k]); X.append(obs["actor"][k]); I.append(k); Y.append(torch.stack((100 * (rx[k, 0] - rx[k, 1]), 100 * ry[k].sum(-1), 100 * (load[k, 0] - load[k, 1]) / load[k].sum(-1)), -1))
torch.save(dict(X=torch.cat(X), E=torch.cat(E), act=[rob.joint_names[j] for j in at._target_ids.tolist()], Y=torch.cat(Y), I=torch.cat(I), fell=fell, B=u.scene["robot"].data.encoder_bias.clone(), names=list(u.scene["robot"].joint_names)), os.environ["OUT"]); print("saved")
