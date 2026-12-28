"""pushes.py <log.bin> [more logs]: every hand push on the standing robot, targets frozen, in a robot or simulator log. One PUSH line each (frequency, damping of the free sway after it), one SUM line per direction.
Env: QUIET deg/s before a push (default 0.5), PEAK smallest push deg/s (1.5), LABEL name of the drive setting. Run it with bash after `source ~/ff_drive/robot_env.sh`."""
import os, sys
import mc_log_ui
import numpy as np

QUIET, PEAK, LABEL = float(os.environ.get("QUIET", .5)), float(os.environ.get("PEAK", 1.5)), os.environ.get("LABEL", "")


def swings(a, floor):
  """Alternate extremes of a, from the largest one, until they fall under floor."""
  d = np.diff(a); pk = np.where(d[:-1] * d[1:] <= 0)[0] + 1; P = []
  for i in pk:
    if P and np.sign(a[i]) == np.sign(a[P[-1]]): P[-1] = i if abs(a[i]) > abs(a[P[-1]]) else P[-1]
    else: P.append(i)
  if not P: return []
  k = int(np.argmax(np.abs(a[P[:4]]))); out = []; floor = max(floor, abs(a[P[k]]) / 5)  # same share of the peak for every setting: friction damps small swings more
  for i in P[k:]:
    if abs(a[i]) < floor: break
    out.append(i)
  return out[:16]


def decay(t, a, floor):
  P = swings(a, floor)
  if len(P) < 4: return None
  tp, lp = t[P], np.log(np.abs(a[P])); sl, c = np.polyfit(tp, lp, 1); f = (len(P) - 1) / 2 / (tp[-1] - tp[0]); w = np.hypot(2 * np.pi * f, sl)
  return dict(peak=a[P[0]], f=f, zeta=-100 * sl / w, half=np.log(2) / -sl if sl < 0 else np.inf, n=len(P), rms=np.std(lp - sl * tp - c))


R = {}
for path in sys.argv[1:]:
  log = mc_log_ui.read_log(path); t = np.asarray(log["t"], float); dt = np.median(np.diff(t)); n = max(1, int(.04 / dt)); k = np.hanning(2 * n + 1); k /= k.sum()
  g = "Accelerometer_angularVelocity_" if "Accelerometer_angularVelocity_x" in log else "FloatingBase_angularVelocity_"
  W = {a: np.convolve(np.degrees(np.nan_to_num(np.asarray(log[g + a], float))), k, "same") for a in "xy"}
  for a in W: W[a] = W[a] - np.median(W[a])
  q = np.degrees(np.stack([np.asarray(log[f"qOut_{i}"], float) for i in range(sum(1 for x in log.keys() if x.startswith("qOut_") and x[5:].isdigit()))], 1))
  still = np.concatenate([[0.], np.abs(np.diff(q, axis=0)).max(1)]) / dt < .5  # deg/s: the targets do not move
  m = np.maximum(np.abs(W["x"]), np.abs(W["y"])); s = int(1 / dt); i = 2 * s
  while i < len(t) - 5 * s:
    if m[i] < PEAK or m[i - 2 * s:i - s // 2].max() > QUIET or still[i - s:i + 4 * s].mean() < .99: i += 1; continue
    e = i + s // 2; nxt = i + 12 * s; pre = m[i - 2 * s:i - s // 2].max()
    ax = "y" if np.abs(W["y"][i:e]).max() > np.abs(W["x"][i:e]).max() else "x"; first = W[ax][i:e][np.argmax(np.abs(W[ax][i:e]))]
    d = {("y", True): "forward", ("y", False): "backward", ("x", True): "right", ("x", False): "left"}[ax, first > 0]
    r = decay(t[i:nxt], W[ax][i:nxt], max(.15, 1.5 * pre))
    if r:
      R.setdefault("fore-aft" if ax == "y" else "sideways", []).append(r)
      print(f"PUSH {LABEL} {t[i]:7.1f}s {d:8s} | peak {abs(r['peak']):4.1f} deg/s | {r['f']:.2f} Hz | damping {r['zeta']:+5.1f} % | half gone in {r['half']:.1f} s | {r['n']} swings, fit {r['rms']:.2f}")
    else: print(f"PUSH {LABEL} {t[i]:7.1f}s {d:8s} | peak {np.abs(W[ax][i:nxt]).max():4.1f} deg/s | too few swings")
    i += 6 * s
for a, L in R.items():
  f, z, h = (np.array([r[x] for r in L]) for x in ("f", "zeta", "half"))
  print(f"SUM {LABEL} {a}: {len(L)} pushes | {np.median(f):.2f} Hz ({f.min():.2f}-{f.max():.2f}) | damping {np.median(z):+.1f} % ({z.min():+.1f} to {z.max():+.1f}) | half gone in {np.median(h):.1f} s")
