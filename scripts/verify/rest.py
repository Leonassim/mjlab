"""rest.py <log.bin>: speed of the leg joints and of the trunk in the first and last 4 s of the rest that follows the last command (see rest.sh)."""
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1]); t = np.asarray(l["t"], float); dt = np.median(np.diff(t)); fs = 1 / dt
v = np.max([np.abs(np.asarray(l["NewRLQPController_velCmd_" + a], float)) for a in "xyz"], 0) > 0.02
q = np.stack([np.nan_to_num(np.asarray(l[f"qIn_{i}"], float)) for i in (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13)], 1) * 57.3
w = np.stack([np.nan_to_num(np.asarray(l["Accelerometer_angularVelocity_" + a], float)) for a in "xyz"], 1) * 57.3
e = np.where(v)[0][-1] + 1; n = int(4 * fs); s = np.gradient(q, axis=0) * fs
k = np.exp(-2j * np.pi * 0); lp = lambda x: np.stack([np.convolve(x[:, i], np.ones(4) / 4, "same") for i in range(x.shape[1])], 1)
s, w = lp(s), lp(w); out = []
for name, a in (("first 4 s", e + int(1.5 * fs)), ("last 4 s", len(t) - n - int(0.3 * fs))):
  x, y = s[a:a + n], w[a:a + n]; f = np.fft.rfftfreq(len(y), dt); Y = np.abs(np.fft.rfft((y[:, 1] - y[:, 1].mean()) * np.hanning(len(y)))); b = f > 0.4
  out.append(f"{name}: legs {np.sqrt((x**2).mean()):.1f} (worst joint {np.sqrt((x**2).mean(0)).max():.1f}) trunk pitch {y[:, 1].std():.1f} roll {y[:, 0].std():.1f} deg/s, {f[b][Y[b].argmax()]:.1f} Hz")
g = np.asarray(l["FloatingBase_position_z"], float) if "FloatingBase_position_z" in l else np.zeros(len(t))
print(f"{(len(t) - e) * dt:.0f} s of rest | " + " | ".join(out) + (" | FALL" if g[-1] < g[max(e - 1, 0)] - 0.15 else ""))
