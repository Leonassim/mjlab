"""commitcheck.py <checkpoint.pt> (DOWN=1: from the top): stairs_commit and stairs_deep on one 6.5 cm block (setup of frontprice.py): capture point past the toe of the carrying foot at the landings on the flat, up and down, and what the two rewards pay"""
import os, sys; sys.argv.append("-"); src = open("scripts/stairs/frontprice.py").read()
if os.environ.get("DOWN") == "1": src = src.replace("torch.ones(N, dtype=torch.bool)", "torch.zeros(N, dtype=torch.bool)").replace('CLIMB_FRAC="1"', 'CLIMB_FRAC="0"').replace('PLATFORM="0.4"', 'PLATFORM="1.6"')
exec(compile(src[: src.index("dt = u.step_dt")], "fp", "exec"))
import statistics as Z
dt = u.step_dt; j = {k: rm._term_names.index(f"stairs_{k}") for k in ("commit", "deep")}; W = {k: rm.get_term_cfg(f"stairs_{k}").weight for k in j}; D = dict(flat=[], up=[], down=[]); TI = dict(flat=[], up=[], down=[]); pay = dict(up=[], down=[]); tot = {k: 0.0 for k in j}; alive = 0; falls = 0
last = []  # the rewards read the landings of the step before
for i in range(int(T / dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=True))
  _, z, h = S._edge_cells(u, 0.0); top = torch.where(_, z, torch.full_like(z, -1e3)).max(-1).values; d = 100 * S._capture_ahead(u).flip(1); falls += int(done.sum())
  for k in j: tot[k] += float(rm._step_reward[:, j[k]].sum()) * dt
  for e, g in last: pay[g].append(float(rm._step_reward[e, j["deep"]]) * dt / W["deep"])
  last = []
  for e, f in torch.nonzero(st.land & (u.episode_length_buf > 60)[:, None]).tolist():
    r = float(top[e, f] - top[e, 1 - f]); g = "up" if r > .03 else "down" if r < -.03 else "flat"; D[g].append(float(d[e, f])); TI[g].append(57.3 * float(torch.stack(S._foot_tilt(u)).abs().max(0).values[e, f]))
    if g != "flat": last.append((e, g))
for g in D: print(f"COMMIT {g:4s} landings {len(D[g]):4d} capture past the toe, cm:", " ".join(f"{x:+.0f}" for x in sorted(D[g])[:: max(1, len(D[g]) // 12)]), "| tilt of the foot, deg:", " ".join(f"{x:.0f}" for x in sorted(TI[g])[:: max(1, len(TI[g]) // 8)]), "| paid", " ".join(f"{x:.2f}" for x in sorted(pay.get(g, []))[:: max(1, len(pay.get(g, [])) // 10)]))
print(f"COMMIT per robot over {T:.0f} s: commit {tot['commit'] / N:+.1f}, deep {tot['deep'] / N:+.1f}, ends {falls} of {N}")
