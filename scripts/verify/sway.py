"""sway.py <log.bin> <set> <direction deg> <push m/s> <time of the push>: frequency and damping of the sway after a push, from the angular speed of the body (pitch for a push forward or back, roll for a push to the side)"""
import subprocess, sys, tempfile, os, numpy as np
R = "import sys, numpy as np, mc_log_ui\nl = mc_log_ui.read_log(sys.argv[1]); np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == 't' or k.startswith(('FloatingBase_orientation_', 'FloatingBase_position_'))})"
f, g, d, v, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
with tempfile.TemporaryDirectory() as T: subprocess.run(["/usr/bin/python3", "-c", R, f, T + "/l.npz"], check=True, stderr=subprocess.DEVNULL); z = dict(np.load(T + "/l.npz"))
t = z["t"]; dt = np.median(np.diff(t)); w, x, y, q = (z[f"FloatingBase_orientation_{a}"] * s for a, s in zip("wxyz", (1, -1, -1, -1)))  # the log holds the inverse
pitch, roll = np.degrees(np.arcsin(np.clip(2 * (w * y - q * x), -1, 1))), np.degrees(np.arctan2(2 * (w * x + y * q), 1 - 2 * (x * x + y * y)))
s = pitch if d in (0, 180) else roll; n = max(1, int(.04 / dt)); k = np.hanning(2 * n + 1); k /= k.sum(); r = np.convolve(np.gradient(s, dt), k, "same")
i0 = int(np.searchsorted(t, t0 + .1)); a = r[i0:]; pre = np.abs(r[(t > t0 - 5) & (t < t0 - .2)]).max(); pk = [i for i in range(1, len(a) - 1) if (a[i] - a[i - 1]) * (a[i + 1] - a[i]) <= 0 and a[i] != a[i - 1]]
P = []
for i in pk:  # alternate extremes only
  if P and np.sign(a[i]) == np.sign(a[P[-1]]): P[-1] = i if abs(a[i]) > abs(a[P[-1]]) else P[-1]
  else: P.append(i)
P = [i for i in P if abs(a[i]) > max(.12, 1.5 * pre)][:16]
if len(P) < 4: print(f"SWAY {g} {d:.0f} {v} too few swings, first peak {np.abs(a).max():.1f} deg/s, before the push {pre:.2f}"); sys.exit()
tp, lp = t[i0 + np.array(P)], np.log(np.abs(a[P])); sl = np.polyfit(tp, lp, 1)[0]; fr = (len(P) - 1) / 2 / (tp[-1] - tp[0]); wn = np.hypot(2 * np.pi * fr, sl)
print(f"SWAY {g} {d:3.0f} {v} | first peak {np.abs(a[P[0]]):4.1f} deg/s | {fr:.2f} Hz | damping {-100 * sl / wn:+5.1f} % | {len(P)} swings, half gone in {np.log(2) / -sl if sl < 0 else np.inf:.1f} s | height {z['FloatingBase_position_z'][-1]:.2f} m")
