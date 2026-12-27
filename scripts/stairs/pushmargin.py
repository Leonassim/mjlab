"""pushmargin.py <checkpoint.pt> <label>: walk on plain ground in the training env, one push every 3 s in a random direction, 0.2 to 0.5 m/s by robot: falls per 100 pushes (deterministic)"""
import sys; LAB = sys.argv[2]; src = open("scripts/stairs/frontprice.py").read(); exec(compile(src[: src.index("dt = u.step_dt")], "fp", "exec"))
import math
r_ = u.scene["robot"]; V = torch.tensor([0.2, 0.3, 0.4, 0.5])[torch.arange(N) % 4]; n = {v: [0, 0] for v in (0.2, 0.3, 0.4, 0.5)}; last = torch.full((N,), -1e9); g = torch.Generator().manual_seed(0); K = int(3 / u.step_dt)
for i in range(int(T / u.step_dt)):
  if i % K == K - 1 and i * u.step_dt > 5:
    a = torch.rand(N, generator=g) * 2 * math.pi; v = torch.cat((r_.data.root_link_lin_vel_w, r_.data.root_link_ang_vel_w), -1).clone(); v[:, 0] += V * torch.cos(a); v[:, 1] += V * torch.sin(a); ok = u.episode_length_buf > 200
    r_.write_root_link_velocity_to_sim(torch.where(ok[:, None], v, torch.cat((r_.data.root_link_lin_vel_w, r_.data.root_link_ang_vel_w), -1))); last = torch.where(ok, torch.tensor(float(i)), last)
    for e in torch.nonzero(ok)[:, 0].tolist(): n[round(float(V[e]), 1)][0] += 1
  with torch.no_grad(): obs, _, done, _ = env.step(pol(obs, stochastic_output=False))
  for e in torch.nonzero(done.bool() & (i - last < K))[:, 0].tolist(): n[round(float(V[e]), 1)][1] += 1; last[e] = -1e9
print(f"PUSHMARGIN {LAB}: " + " | ".join(f"{v} m/s {b}/{a} ({100 * b / max(a, 1):.0f} %)" for v, (a, b) in n.items()))
