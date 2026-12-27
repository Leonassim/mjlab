"""obsgap.py <checkpoint.pt> <bench.npz>...: what the policy reads in the training env (plain ground, walking) against a mc_mujoco log (X: 50 Hz observations of the walk, before any fall), channel by channel"""
import sys; B = sys.argv[2:]; sys.argv[2:] = ["-"]; src = open("scripts/stairs/frontprice.py").read(); exec(compile(src[: src.index("dt = u.step_dt")], "fp", "exec"))
import numpy as np
om = u.observation_manager; g = "actor"; names = []
for k, d in zip(om.active_terms[g], om.group_obs_term_dim[g]): names += [f"{k}[{i}]" for i in range(int(np.prod(d)))]
X = []
for i in range(int(T / u.step_dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=False))
  if i * u.step_dt > 5: o = obs["actor"]; m = ~(st.arrived | st.paused) & (u.episode_length_buf > st.cmd_on + 50); X.append(o[m].clone())
X = torch.cat(X).numpy()[:, :126]; mu, sd = X.mean(0), X.std(0) + 1e-6
print(f"OBSGAP training samples {len(X)}, names {len(names)}")

for b in B:
  Y = np.load(b)["X"][:, :126]; Y = Y[np.abs(Y).sum(1) > 0][100:500]; d = (Y.mean(0) - mu) / sd; r = Y.std(0) / sd
  print("OBSGAP", b.split("/")[-1], "mean shifted, in training std:", " | ".join(f"{names[j]} {d[j]:+.1f} ({mu[j]:+.3f} -> {Y[:, j].mean():+.3f})" for j in np.argsort(-abs(d))[:14]))
  print("OBSGAP", b.split("/")[-1], "spread against training:", " | ".join(f"{names[j]} x{r[j]:.1f}" for j in np.argsort(-r)[:12]))
