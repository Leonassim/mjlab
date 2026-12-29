"""shaking.py <log.bin> <label>: SHAKE lines, the shaking of the legs without the walking movement, on a robot log or a mc_mujoco log.
For each walk at a constant command, every stride (cut at the knee) is compared with the mean of the other strides of the same walk: the rest is the shaking,
rms over the joints of the legs, 2-12 Hz [deg/s]. The 2-6 Hz figure of the REAL line also counts the harmonics of the walk: it doubles when the robot only steps quicker."""
import sys, numpy as np, mc_log_ui
L = mc_log_ui.read_log(sys.argv[1]); lab = sys.argv[2]; t = np.asarray(L["t"], float); dt = np.median(np.diff(t)); g = lambda k: np.nan_to_num(np.asarray(L[k], float))
c = np.stack([g(f"NewRLQPController_velCmd_{a}") for a in "xyz"], 1); n = int(1 / dt); LEG = {0: range(0, 6), 1: range(8, 14)}
still = np.ones(len(t), bool); still[n:] = np.abs(c[n:] - c[:-n]).max(1) < 0.06  # the command of one second ago
ok = still & (np.linalg.norm(c, axis=1) > 0.08); e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])); out = []

def rms(x):
  f = np.fft.rfftfreq(len(x), dt); w = np.hanning(len(x)); p = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2 / (w ** 2).sum() / len(x) * 2
  return p[(f >= 2) & (f < 12)].sum()

for i, j in zip(e[::2], e[1::2]):
  if (j - i) * dt < 5: continue
  P = []; F = []
  for s, J in LEG.items():
    kn = g(f"qIn_{3 + 8 * s}")[i:j]; m = kn.mean() + .5 * kn.std(); ev = []
    for u in np.flatnonzero((kn[:-1] < m) & (kn[1:] >= m)):
      if not ev or (u - ev[-1]) * dt > .9: ev.append(u)
    if len(ev) < 4: continue
    a, b = ev[0], ev[-1]; N = len(ev) - 1; ph = np.interp(np.arange(a, b), ev, np.arange(N + 1)); F += list(np.diff(ev) * dt); k = np.minimum(ph.astype(int), N - 1); z = ((ph - k) * 400).astype(int) % 400
    for q in J:
      d = np.degrees(np.gradient(g(f"qIn_{q}")[i:j], dt))[a:b]; C = np.array([np.interp(o + np.linspace(0, 1, 400, endpoint=False), ph, d) for o in range(N)])
      P.append((rms(d), rms(d - ((C.sum(0) - C) / (N - 1))[k, z]) * (N - 1) / N))
  if not P: continue
  P = np.sqrt(np.mean(P, 0)); out.append(P[1])
  print(f"SHAKE {lab} {t[i]:.0f}-{t[j - 1]:.0f} s command {' '.join(f'{x:+.2f}' for x in np.median(c[i:j], 0))} | stride {np.mean(F):.2f} s +- {100 * np.std(F) / np.mean(F):.0f} % | legs 2-12 Hz {P[0]:.1f} with the walk, {P[1]:.1f} deg/s without it")
print(f"SHAKE {lab} worst walk {max(out):.1f} deg/s without the walking movement ({len(out)} walks)" if out else f"SHAKE {lab} no walk of 5 s at a constant command")
