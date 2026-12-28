"""lungecheck.py <checkpoint.pt>: first foot on one 6.5 cm block (setup of commitcheck.py): step length from ankle to ankle, heel over the void, and distance left between the toe of the waiting foot and the edge"""
import os, sys; src = open("scripts/stairs/commitcheck.py").read()
exec(compile(src[: src.index("import statistics as Z")], "cc", "exec"))
import statistics as Z
dt = u.step_dt; L = []; falls = 0; E = S.PLATFORM / 2; pts = torch.tensor(S._SOLE_PTS); rob = u.scene["robot"].data
for i in range(int(T / dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=os.environ.get("STO", "0") == "1"))
  falls += int(done.sum()); p, q = rob.body_link_pos_w[:, st.foot_ids], rob.body_link_quat_w[:, st.foot_ids]
  w = S._rotate(q[:, :, None].expand(-1, -1, 2, -1), pts.expand(*p.shape[:2], 2, 3)) + p[:, :, None]; s = ((w[..., :2] - st.center[:, None, None]) * st.u[:, None, None]).sum(-1)  # distance from the centre of the block, heel and toe of each foot
  s = s * torch.sign(s.mean((1, 2)))[:, None, None]; v = torch.sqrt((st.com_vel[:, :2] ** 2).sum(-1))
  for e, f in torch.nonzero(st.land & (u.episode_length_buf > 60)[:, None]).tolist():
    a, b = s[e, f], s[e, 1 - f]
    if float(a.min()) < E - .02 and float(b.min()) > E - .005 and float(b.min()) < E + .3 and abs(float(a[0] - a[1])) > .2: L.append((100 * float(b.mean() - a.mean()), 100 * float(a.max() - E), 100 * float(b.min() - E), 100 * float(v[e])))
q = lambda v: "{:.1f} ({:.1f} to {:.1f})".format(Z.median(v), sorted(v)[len(v) // 10], sorted(v)[-1 - len(v) // 10])
if L: print(f"LUNGE {len(L)} first steps on the block, median and 80 % range, cm: step {q([a[0] for a in L])}, heel over the void {q([a[1] for a in L])}, toe of the waiting foot to the edge {q([a[2] for a in L])}, body {q([a[3] for a in L])} cm/s | ends {falls} of {N}")
