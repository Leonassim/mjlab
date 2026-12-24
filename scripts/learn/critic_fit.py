"""critic_fit.py <data.npz ...>: how well a critic could predict the return from its present inputs, and with each group of missing ones.
Same network as training (512-256-128), fitted on three quarters of the robots, scored on the others."""
import sys
import numpy as np
import torch
torch.set_num_threads(12)
F = [np.load(f) for f in sys.argv[1:]]
cut = lambda k: torch.tensor(np.concatenate([f[k].astype(np.float32) for f in F], 1))  # (T, robots, dim)
y, v, obs = cut("y"), cut("v"), cut("obs")
X = {k[2:]: cut(k) for k in F[0].files if k.startswith("x_")}
n = y.shape[1]; te = torch.arange(n) % 4 == 0; tr = ~te
ev = lambda p, y: float(1 - (y - p).var() / y.var())
print(f"{y.numel()} samples, {n} robots | critic as trained: {ev(v[:, te], y[:, te]):.3f}")
mu, sd = y[:, tr].mean(), y[:, tr].std()
sets = {"present inputs": [], "+ gravity": ["gravity"], "+ feet": ["feet"], "+ timers": ["timers"], "+ gravity, feet": ["gravity", "feet"], "+ all": list(X)}
for name, ks in sets.items():
  res = []
  for seed in range(2):
    torch.manual_seed(seed)
    A = torch.cat([obs] + [X[k] for k in ks], -1)
    m, s = A[:, tr].flatten(0, 1).mean(0), A[:, tr].flatten(0, 1).std(0) + 1e-2
    A = ((A - m) / s).clamp(-10, 10)
    a, b, at, bt = A[:, tr].flatten(0, 1), ((y[:, tr] - mu) / sd).flatten(), A[:, te].flatten(0, 1), y[:, te].flatten()
    d = [a.shape[1], 512, 256, 128, 1]
    net = torch.nn.Sequential(*[l for i in range(4) for l in ((torch.nn.Linear(d[i], d[i + 1]), torch.nn.ELU()) if i < 3 else (torch.nn.Linear(d[i], d[i + 1]),))])
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2); best = -9
    for ep in range(12):
      for i in torch.randperm(len(a)).split(4096):
        loss = (net(a[i]).squeeze(-1) - b[i]).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
      with torch.no_grad(): best = max(best, ev(net(at).squeeze(-1) * sd + mu, bt))
    res.append(best)
  print(f"{name:18s} explained variance on unseen robots {np.mean(res):.3f} ({', '.join(f'{r:.3f}' for r in res)})", flush=True)
