"""straddle.py <label> <out.pt of frontprice.py>...: landings by share of the sole over the lower side of an edge, and the falls that follow within 1.5 s"""
import sys, torch
B = [(-1, 0.02, "flat on one level"), (0.02, 0.35, "up to a third over"), (0.35, 0.65, "about half over"), (0.65, 2, "only the tip on top")]; C = {b[2]: [0, 0] for b in B}
for p in sys.argv[2:]:
  d = torch.load(p); L, V, D, dt = d["load"], d["void"], d["done"], d["dt"]; n = len(L); w, k = int(1.5 / dt), int(0.08 / dt)
  for e in range(L.shape[1]):
    end = int(D[:, e].float().argmax()) if D[:, e].any() else n - 1; fell = bool(D[end, e])
    for f in (0, 1):
      on = L[: end + 1, e, f] > 60.0
      for i in torch.nonzero(on[1:] & ~on[:-1])[:, 0].tolist():
        i = min(i + 1 + k, end); v = float(V[i, e, f])
        if i + w > n - 1 and not fell: continue
        c = C[next(b[2] for b in B if b[0] < v <= b[1])]; c[0] += 1; c[1] += fell and end - i <= w
print(f"STRADDLE {sys.argv[1]}: " + " | ".join(f"{k} {b} falls / {a} ({100 * b / max(a, 1):.0f} %)" for k, (a, b) in C.items()))
