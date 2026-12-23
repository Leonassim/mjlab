"""lag.py <log.bin> <label>: encoder vs command (qOut) while walking: best-fit delay [ms], amplitude ratio 0.5-6 Hz, rms error [deg], per leg joint group."""
import subprocess, sys, tempfile, numpy as np
with tempfile.TemporaryDirectory() as d:
  subprocess.run(["/usr/bin/python3", "-c", """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == 't' or any(x in k for x in ('qIn_', 'qOut_', 'velCmd_')) and np.asarray(v).dtype.kind in 'fiu'})""", sys.argv[1], d + "/l.npz"], check=True)
  L = dict(np.load(d + "/l.npz"))
t = L["t"]; dt = np.median(np.diff(t)); mv = np.max([np.abs(L["NewRLQPController_velCmd_" + a]) for a in "xyz"], 0) > 0.1
i0, i1 = np.where(mv)[0][[0, -1]]
f = np.fft.rfftfreq(i1 - i0, dt); band = (f > 0.5) & (f < 6)
out = []
for name, idx in (("hipY", (0, 8)), ("hipR", (1, 9)), ("hipP", (2, 10)), ("knee", (3, 11)), ("ankR", (4, 12)), ("ankP", (5, 13))):
  r = []
  for j in idx:
    a, b = L[f"qOut_{j}"][i0:i1], L[f"qIn_{j}"][i0:i1]
    ok = np.isfinite(a) & np.isfinite(b); a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    A, B = np.fft.rfft(a - a.mean())[band], np.fft.rfft(b - b.mean())[band]
    H = (B * A.conj()).sum() / (abs(A) ** 2).sum()
    taus = np.arange(-20, 80, 1e-3 * 1000) * 1e-3
    k = max(taus, key=lambda T: (B * A.conj() * np.exp(2j * np.pi * f[band] * T)).sum().real)
    r.append((k * 1e3, np.sqrt((abs(B) ** 2).sum() / (abs(A) ** 2).sum()), np.degrees(np.sqrt(np.mean((a - b) ** 2)))))
  m = np.mean(r, 0); out.append(f"{name} {m[0]:.0f}ms x{m[1]:.2f} {m[2]:.2f}deg")
print("LAG", sys.argv[2], "|", " | ".join(out))
