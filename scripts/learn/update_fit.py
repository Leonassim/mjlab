"""update_fit.py <checkpoint .pt> <data.pt ...>: what ONE learning iteration makes of a batch, for several learner settings, judged on robots it did not
learn from. gain = mean of (new/old probability x normalised advantage): the improvement promised on unseen data. KL = how far the policy moved."""
import os, sys, copy
from dataclasses import asdict
import torch
os.environ.setdefault("RHPS1_STAIRS", "1")
torch.set_num_threads(12)
D = [torch.load(f) for f in sys.argv[2:]]
cat = lambda k: torch.cat([d[k] for d in D], 1)
A, C, X, MU, LP, V, R, DN = (cat(k) for k in ("a", "c", "act", "mu", "logp", "v", "r", "d")); last = torch.cat([d["last"] for d in D])
T, N = V.shape; nxt = torch.cat([V[1:], last[None]]); adv = torch.zeros_like(V)
for t in reversed(range(T)):
  end = (t + 1) % 24 == 0 or t == T - 1
  adv[t] = R[t] + 0.99 * nxt[t] * (1 - DN[t]) - V[t] + (0 if end else 0.99 * 0.95 * (1 - DN[t]) * adv[t + 1])
ret = adv + V
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False); sa, sc = ck["actor_state_dict"], ck["critic_state_dict"]
def norm(sd, x): return (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
def mlp(sd, x):
  for i in (0, 2, 4, 6):
    x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
    if i < 6: x = torch.nn.functional.elu(x)
  return x
def actor(sd, x):  # x normalised: 126 body inputs then the 325 of the height map through its encoder
  s = x[:, 126:]
  s = torch.nn.functional.elu(s @ sd["scan_encoder.0.weight"].T + sd["scan_encoder.0.bias"]); s = torch.nn.functional.elu(s @ sd["scan_encoder.2.weight"].T + sd["scan_encoder.2.bias"])
  return mlp(sd, torch.cat([x[:, :126], s], -1))
te = torch.arange(N) % 3 == 0; tr = ~te
f = lambda x, m: x[:, m].flatten(0, 1)
An, Cn = norm(sa, A), norm(sc, C)
with torch.no_grad(): print("network rebuilt, largest error on the means", float((actor(sa, f(An, te)) - f(MU, te)).abs().max()))
nrm = lambda a: (a - a.mean()) / a.std()
print(f"{int(tr.sum()) * T} samples to learn from, {int(te.sum()) * T} to judge | advantage std {adv.std():.2f}, unexplained error of the critic {adv.pow(2).mean().sqrt():.2f}")
def run(lr, legs, clip=0.2, vclip=True, epochs=5, mbs=4, aug=1.0, ent=0.002, clr=None):
  torch.manual_seed(0)
  w = torch.ones(30)
  if legs: w[:18] = 0
  a = {k: v.clone().requires_grad_(k.startswith(("mlp", "scan", "distribution"))) for k, v in sa.items()}
  c = {k: v.clone().requires_grad_(k.startswith("mlp")) for k, v in sc.items()}
  pa, pc = [v for v in a.values() if v.requires_grad], [v for v in c.values() if v.requires_grad]
  oa, oc = torch.optim.Adam(pa, lr), torch.optim.Adam(pc, clr or lr)
  sd0 = sa["distribution.std_param"]
  lpf = lambda mu, sd, x: ((torch.distributions.Normal(mu, sd).log_prob(x)) * w).sum(-1)
  oA, oC, x, m0, rt, v0 = f(An, tr), f(Cn, tr), f(X, tr), f(MU, tr), f(ret, tr), f(V, tr)
  ad = nrm(f(adv, tr)); l0 = lpf(m0, sd0, x).detach()
  for e in range(epochs):
    for i in torch.randperm(len(x)).chunk(mbs):
      mu, sd = actor(a, oA[i]), a["distribution.std_param"]
      ratio = torch.exp(lpf(mu, sd, x[i]) - l0[i])
      s = torch.max(-ad[i] * ratio, -ad[i] * ratio.clamp(1 - clip, 1 + clip)).mean() - ent * (torch.distributions.Normal(mu, sd).entropy() * w).sum(-1).mean()
      oa.zero_grad(); s.backward(); torch.nn.utils.clip_grad_norm_(pa, 1.0); oa.step()
      v = mlp(c, oC[i]).squeeze(-1); lv = (v - rt[i]).pow(2)
      if vclip: lv = torch.max(lv, (v0[i] + (v - v0[i]).clamp(-0.2, 0.2) - rt[i]).pow(2))
      oc.zero_grad(); lv.mean().backward(); torch.nn.utils.clip_grad_norm_(pc, 1.0); oc.step()
  with torch.no_grad():
    mu, sd = actor(a, f(An, te)), a["distribution.std_param"]; m0t = f(MU, te)
    kl = (torch.distributions.kl_divergence(torch.distributions.Normal(m0t, sd0), torch.distributions.Normal(mu, sd)) * w).sum(-1).mean()
    r = torch.exp(lpf(mu, sd, f(X, te)) - lpf(m0t, sd0, f(X, te)).detach()); at = nrm(f(adv, te))
    gain = (r * at).view(T, -1).mean(0)  # per robot
    ev = lambda v: 1 - (f(ret, te) - v).var() / f(ret, te).var()
    vt = mlp(c, f(Cn, te)).squeeze(-1)
  return f"KL {kl:.4f} | gain {gain.mean():+.4f} +- {gain.std() / len(gain) ** .5:.4f} | critic error {(f(ret, te) - f(V, te)).pow(2).mean().sqrt():.2f} -> {(f(ret, te) - vt).pow(2).mean().sqrt():.2f}"
for name, kw in (("as now: lr 1e-4, 30 joints, value clip", dict(lr=1e-4, legs=False)), ("lr 1e-4, legs", dict(lr=1e-4, legs=True)), ("lr 3e-4, 30 joints", dict(lr=3e-4, legs=False)),
                 ("lr 3e-4, legs", dict(lr=3e-4, legs=True)), ("lr 1e-3, legs", dict(lr=1e-3, legs=True)), ("lr 1e-4, legs, no value clip", dict(lr=1e-4, legs=True, vclip=False)),
                 ("lr 3e-4, legs, no value clip", dict(lr=3e-4, legs=True, vclip=False)), ("lr 1e-3, legs, no value clip", dict(lr=1e-3, legs=True, vclip=False)),
                 ("lr 3e-4, legs, no clip, 10 epochs", dict(lr=3e-4, legs=True, vclip=False, epochs=10)), ("lr 3e-4, legs, no clip, 16 mini-batches", dict(lr=3e-4, legs=True, vclip=False, mbs=16))):
  print(f"{name:42s} {run(**kw)}", flush=True)
