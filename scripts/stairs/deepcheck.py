"""deepcheck.py <checkpoint.pt>: stairs_deep against the exact overhang of the heel (sole_overhang) of the higher foot at each payment, on one 6.5 cm step (setup of frontprice.py)"""
import sys; sys.argv.append("-"); src = open("scripts/stairs/frontprice.py").read(); exec(compile(src[: src.index("dt = u.step_dt")], "fp", "exec"))
j = rm._term_names.index("stairs_deep"); w = rm.get_term_cfg("stairs_deep").weight; A = []; first = torch.zeros(N); ev = 0
for i in range(int(T / u.step_dt)):
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=True))
  r = rm._step_reward[:, j] * u.step_dt / w; ov = S.sole_overhang(u).gather(1, rob.body_link_pos_w[:, st.foot_ids, 2].argmax(-1, keepdim=True))[:, 0]; first += r > 0
  A += [(float(ov[e]), float(r[e])) for e in torch.nonzero(r > 0)[:, 0].tolist()]
print(f"DEEP payments {len(A)}, most for one robot {int(first.max())}, robots paid {int((first > 0).sum())} of {N}")
for a, b in sorted(A): print(f"DEEP heel out {100 * a:5.1f} cm  paid {b:.2f}  expected {min(1, max(0, (.16 - a) / .12)):.2f}")
