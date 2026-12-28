"""steepcheck.py <checkpoint.pt> (DOWN=1: from the top): stairs_steep on one 6.5 cm block (setup of commitcheck.py): cm the foot still travels during the last 2 cm of its descent, for the landings up and down, and the cost per robot"""
import os, sys; src = open("scripts/stairs/commitcheck.py").read()
exec(compile(src[: src.index("import statistics as Z")], "cc", "exec"))
dt = u.step_dt; j = rm._term_names.index("stairs_steep"); W = rm.get_term_cfg("stairs_steep").weight; D = dict(up=[], down=[]); tot = 0.0; falls = 0; z0 = None
for i in range(int(T / dt)):
  z0 = u._steep_z.clone() if hasattr(u, "_steep_z") else None
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=os.environ.get("STO", "0") == "1"))
  falls += int(done.sum()); tot += float(rm._step_reward[:, j].sum()) * dt
  if z0 is None or not hasattr(u, "_steep_d"): continue
  for e, f in torch.nonzero(~torch.isnan(u._steep_d)).tolist(): D["up" if u._steep_z[e, f] > z0[e, f] else "down"].append(100 * float(u._steep_d[e, f]))
for g in D: v = sorted(D[g]); n = len(v); print(f"STEEP {g:4s} landings {n:4d} travel over the last 2 cm, cm:", " ".join(f"{x:.1f}" for x in v[:: max(1, n // 12)]), f"| median {v[n // 2]:.1f}" if n else "")
print(f"STEEP per robot over {T:.0f} s, at weight -4 per cm: {-4 * tot / N / abs(W) * -1 if W else 0:+.1f} | ends {falls} of {N}")
