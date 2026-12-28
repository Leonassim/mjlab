"""symmetry.py <log.bin> <label>: left against right in the forward walk: how far each foot lands ahead of the other, its lift, how long it carries; and which foot is ahead at rest"""
import sys, os, numpy as np
src = open("scripts/stairs/walk_metrics.py").read()
exec(compile(src[:src.index("\ndef bands(")], "wm", "exec"))
h = R[:, :2, 0] / np.linalg.norm(R[:, :2, 0], axis=1)[:, None]; ahead = 100 * ((fp[:, 0, :2] - fp[:, 1, :2]) * h).sum(1)  # left ahead of right, cm
sole = np.stack([(fp[:, j] + fR[:, j] @ np.array([.015, 0, -.10]))[:, 2] for j in (0, 1)], 1)
fwd = ok & (vc[:, 0] > .03) & (np.abs(vc[:, 1]) < .02) & (np.abs(vc[:, 2]) < .02); S = [[], []]; L = [[], []]; C = [[], []]
for j in (0, 1):
  on = F[:, j] > 60; up = np.where(on[1:] & ~on[:-1])[0] + 1; dn = np.where(~on[1:] & on[:-1])[0] + 1
  for k in up:
    a = dn[dn < k]
    if not len(a) or k - a[-1] < .15 * fs or not fwd[max(0, k - int(1.0 * fs)):k + 1].all(): continue
    S[j].append(ahead[k] * (1 if j == 0 else -1)); L[j].append(100 * (sole[a[-1]:k, j].max() - sole[a[-1], j])); b = dn[dn > k]
    if len(b): C[j].append((b[0] - k) / fs)
f = lambda a: f"{np.mean(a):5.1f} +- {np.std(a):.1f}" if len(a) else "-"
print(f"SYM {lab} | lands ahead of the other foot, cm: left {f(S[0])}, right {f(S[1])} (n {len(S[0])}, {len(S[1])}) | lift, cm: left {f(L[0])}, right {f(L[1])} | carries, s: left {np.mean(C[0]) if C[0] else 0:.2f}, right {np.mean(C[1]) if C[1] else 0:.2f}"
      f" | the steps differ by {abs(np.mean(S[0]) - np.mean(S[1])) if S[0] and S[1] else float('nan'):.1f} cm | at rest left ahead by {np.median(ahead[rest]) if rest.any() else float('nan'):+.1f} cm")
