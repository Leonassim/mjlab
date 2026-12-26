"""contactfit.py <mapattack .pt files>: do the falls follow what the foot meets, or the size of the map's error? Both predictors are fitted on a few simple kinds of error, then
predict the fall rate of every other kind, never seen by the fit. Kill rule of the paper's idea: the contact numbers must predict the unseen kinds clearly better than the map error."""
import sys, numpy as np, torch
D = [torch.load(f) for f in sys.argv[1:]]; kinds = D[0]["kinds"]
k = np.concatenate([d["kind"].numpy() for d in D]); m = np.concatenate([d["mag"].numpy() for d in D]).round(3); y = np.concatenate([d["fell"].numpy() for d in D]).astype(float)
F = np.concatenate([d["feel"].numpy() for d in D]).clip(0, 10); E = 100 * np.concatenate([d["err"].numpy() for d in D])[:, None]
FIT = ("right", "step drawn lower", "step drawn higher", "step seen too far", "step seen too near", "step not seen", "ghost block"); tr = np.isin(k, [kinds.index(x) for x in FIT])
def fit(X):  # ridge logistic, square terms, Newton
  mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = (X - mu) / sd; Z = np.c_[np.ones(len(Z)), Z, Z ** 2]; w = np.zeros(Z.shape[1]); R = np.eye(len(w)) * 1.0; R[0, 0] = 1e-6
  for _ in range(50):
    p = 1 / (1 + np.exp(-Z[tr] @ w)); w -= np.linalg.solve((Z[tr] * (p * (1 - p))[:, None]).T @ Z[tr] + R, Z[tr].T @ (p - y[tr]) + R @ w)
  return 1 / (1 + np.exp(-Z @ w))
P = {"contact": fit(F), "map error": fit(E), "constant": np.full(len(y), y[tr].mean())}
def auc(p, y): a, b = p[y == 1], p[y == 0]; return float("nan") if not len(a) or not len(b) else ((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
print(f"robots {len(y)}, fit on {tr.sum()} ({', '.join(FIT)}), fall rate {y[tr].mean():.2f}; predicted {(~tr).sum()}, fall rate {y[~tr].mean():.2f}")
C = sorted({(a, b) for a, b in zip(k[~tr], m[~tr])}); obs = np.array([y[(k == a) & (m == b)].mean() for a, b in C]); n = np.array([((k == a) & (m == b)).sum() for a, b in C])
for q, p in P.items():
  pr = np.array([p[(k == a) & (m == b)].mean() for a, b in C]); r = np.corrcoef(pr, obs)[0, 1] if pr.std() > 1e-9 else float("nan")
  print(f"FIT {q:10s} unseen kinds: error of the fall rate {100 * np.average(np.abs(pr - obs), weights=n):.0f} points, correlation {r:.2f}, separates falls {auc(p[~tr], y[~tr]):.2f} (0.5 = chance), Brier {np.mean((p[~tr] - y[~tr]) ** 2):.3f}")
pc, pe = P["contact"], P["map error"]
for a, b in C: s = (k == a) & (m == b); print(f"  {kinds[a]:16s}{b:6} fell {y[s].mean():.2f} contact {pc[s].mean():.2f} map {pe[s].mean():.2f} | early {F[s, 0].mean():.1f} late {F[s, 1].mean():.1f} riser {F[s, 2].mean():.1f} cm support {F[s, 3].mean():.2f}")
