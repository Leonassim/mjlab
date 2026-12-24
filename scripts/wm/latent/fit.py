"""fit.py: what a small memory network recovers from the robot's own sensors, learnt on data.sh, then read on the robot's logs (real.py).
Inputs, 50 Hz: gyro, tilt, twelve leg encoders and speeds; no foot force. Outputs: base speed, which feet carry the robot, chance of a fall within 1 s.
Compared with Waiko (healthy, and with the left foot sensor stuck), with the same network without memory and with ten instants stacked."""
import glob, os, sys
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
D, DR = "logs/wm/latent", "logs/wm/latent_real"
import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.RHPS1.rhps1_constants import RHPS1_INIT_STATE as I0
LEGS = [f"{s}_{j}" for s in "LR" for j in ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")]
Q0 = np.array([I0.joint_pos[j] for j in LEGS], dtype=np.float32)
sim_in = lambda x: np.concatenate([x[..., 15:21], x[..., 39:51] + Q0, x[..., 69:81]], -1)  # gyro, gravity, encoders, speeds
F = sorted(glob.glob(D + "/*.npz")); S = [np.load(f) for f in F]
cat = lambda k: torch.tensor(np.concatenate([z[k].swapaxes(0, 1) for z in S]))  # (robots, T, ...)
X, V, LD, FALL, NEW, WOK, WBAD = torch.tensor(np.concatenate([sim_in(z["x"]).swapaxes(0, 1) for z in S])), cat("v"), cat("load"), cat("fall"), cat("new"), cat("wok"), cat("wbad")
n, T = X.shape[:2]; te = torch.arange(n) % 4 == 0; tr = ~te
mu, sd = X[tr].flatten(0, 1).mean(0), X[tr].flatten(0, 1).std(0) + 1e-3; Xn = ((X - mu) / sd).clamp(-8, 8)
soon = torch.zeros(n, T); H = 50  # a fall within 1 s
for i, t in torch.nonzero(FALL): soon[i, max(0, t - H):t + 1] = 1
start = torch.zeros(n, T, dtype=torch.long); cur = torch.zeros(n, dtype=torch.long)
for t in range(T): cur = torch.where(NEW[:, t], torch.full_like(cur, t), cur); start[:, t] = cur
print(f"{len(F)} files, {n} robots x {T / 50:.0f} s, {int(FALL.sum())} falls | learnt on {int(tr.sum())} robots, judged on {int(te.sum())}")
Y = torch.cat([V, (LD > 85).float()], -1)

class Net(nn.Module):
  def __init__(self, kind, h=128):
    super().__init__(); self.kind = kind; d = Xn.shape[-1] * (10 if kind == "ten instants" else 1)
    self.inp = nn.Sequential(nn.Linear(d, h), nn.ELU()); self.mid = nn.GRU(h, h, batch_first=True) if kind == "memory" else nn.Sequential(nn.Linear(h, h), nn.ELU())
    self.out = nn.Linear(h, 6)
  def forward(self, x, hid=None):
    if self.kind == "ten instants":
      p = torch.cat([x[:, :1].expand(-1, 9, -1), x], 1); x = torch.cat([p[:, 9 - k:p.shape[1] - k] for k in range(10)], -1)
    z = self.inp(x)
    if self.kind == "memory": z, hid = self.mid(z, hid); return self.out(z), hid
    return self.out(self.mid(z)), None

ends = torch.nonzero(torch.ones(n, T, dtype=torch.bool) & ((torch.arange(T)[None] - start) >= 99)); ends = ends[tr[ends[:, 0]]]
risky = ends[soon[ends[:, 0], ends[:, 1]] > 0]
def train(kind, its=2500, B=192, W=100):
  torch.manual_seed(0); net = Net(kind); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, its)
  for it in range(its):
    a = ends[torch.randint(len(ends), (B * 3 // 4,))]; b = risky[torch.randint(len(risky), (B // 4,))]; e = torch.cat([a, b])
    t = e[:, 1:] - W + 1 + torch.arange(W)[None]; i = e[:, :1].expand(-1, W)
    p, _ = net(Xn[i, t]); y = Y[i, t]; w = torch.ones(W); w[:15] = 0
    loss = (((p[..., :3] - y[..., :3]) ** 2).sum(-1) * w).mean() * 20 + (nn.functional.binary_cross_entropy_with_logits(p[..., 3:5], y[..., 3:], reduction="none").mean(-1) * w).mean() \
      + (nn.functional.binary_cross_entropy_with_logits(p[..., 5], soon[i, t], reduction="none") * w).mean()
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
  return net.eval()

def play(net, x, new):  # whole sequences, memory cleared at each restart
  if net.kind != "memory": return net(x)[0]
  out, h = [], torch.zeros(1, x.shape[0], 128)
  for t in range(x.shape[1]): h = h * (~new[:, t])[None, :, None]; p, h = net(x[:, t:t + 1], h); out.append(p)
  return torch.cat(out, 1)

ok = (torch.arange(T)[None] - start) >= 25
walk = ok & (V[..., :2].norm(dim=-1) > 0.03) & (soon == 0)
rms = lambda p: float(100 * ((p[te] - V[te])[walk[te]][:, :2] ** 2).sum(-1).mean() ** 0.5)
print(f"base speed error while walking, cm/s rms: Waiko healthy {rms(WOK):.1f} | Waiko with the left foot sensor stuck on the ground {rms(WBAD):.1f}")
nets = {}
with torch.no_grad(): pass
for kind in ("one instant", "ten instants", "memory"):
  net = nets[kind] = train(kind)
  with torch.no_grad(): P = play(net, Xn[te], NEW[te])
  r = torch.sigmoid(P[..., 5]); calm = ok[te] & (soon[te] == 0)
  c = ((P[..., 3:5] > 0) == (Y[te][..., 3:] > 0))[ok[te]].float().mean()
  e = float(100 * ((P[..., :3] - V[te])[walk[te]][:, :2] ** 2).sum(-1).mean() ** 0.5)
  # alarm = risk above a threshold for 3 instants; threshold giving one false alarm per 10 minutes of robot time
  r3 = torch.minimum(r, torch.minimum(torch.roll(r, 1, 1), torch.roll(r, 2, 1))); r3[:, :2] = 0
  best = None
  for th in torch.sigmoid(torch.linspace(-1, 14, 90, dtype=torch.float64)).float():
    al = (r3 > th) & calm; first = al & ~torch.roll(al, 1, 1); fa = float(first.sum()) / (float(calm.sum()) / 3000)
    if fa <= 0.1: best = float(th); break
  lead = []
  for i, t in torch.nonzero(FALL[te]):
    s0 = int(start[te][i, t]); a = torch.nonzero(r3[i, max(s0, t - 100):t + 1] > (best or 1.0))
    lead.append((int(t) - max(s0, int(t) - 100) - int(a[0])) / 50 if len(a) else 0.0)
  lead = np.array(lead); print(f"{kind:13s} speed error {e:4.1f} cm/s | which foot carries: right {100 * c:.1f} % | falls announced {100 * (lead > 0).mean():.0f} %, median {np.median(lead):.2f} s before the end, at 1 false alarm per 10 min (threshold {best if best is None else round(best, 6)})", flush=True)
  net.th = best
torch.save({"nets": {k: (v.state_dict(), v.th) for k, v in nets.items()}, "mu": mu, "sd": sd}, D + "/memory.pt")
