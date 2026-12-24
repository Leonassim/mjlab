"""hipload.py <log.bin> <label>: hip roll and pitch while one foot carries the body (walking): target minus encoder, what a hip without integral no longer corrects [deg]."""
import subprocess, sys, tempfile, numpy as np
with tempfile.TemporaryDirectory() as d:
  subprocess.run(["/usr/bin/python3", "-c", """
import sys, numpy as np, mc_log_ui
l = mc_log_ui.read_log(sys.argv[1])
np.savez(sys.argv[2], **{k: np.asarray(v, float) for k, v in l.items() if k == 't' or any(x in k for x in ('qIn_', 'qOut_', 'velCmd_', 'FootForceSensor_fz')) and np.asarray(v).dtype.kind in 'fiu'})""", sys.argv[1], d + "/l.npz"], check=True)
  L = dict(np.load(d + "/l.npz"))
F = np.stack([np.abs(L[s + "FootForceSensor_fz"]) for s in ("Left", "Right")], 1)
mv = np.max([np.abs(L["NewRLQPController_velCmd_" + a]) for a in "xyz"], 0) > 0.1
out = []
for name, idx in (("roll", (1, 9)), ("pitch", (2, 10))):
  m, p = [], []
  for s, j in enumerate(idx):
    on = mv & (F[:, s] > 300) & (F[:, 1 - s] < 20)
    e = np.degrees(L[f"qOut_{j}"] - L[f"qIn_{j}"])[on]; e = e[np.isfinite(e)]
    if len(e): m.append(np.mean(e) * (1 if s == 0 or name == "pitch" else -1)); p.append(np.percentile(np.abs(e), 95))
  out.append(f"{name} mean {np.mean(m):+.2f} p95 {np.mean(p):.2f}" if m else f"{name} -")
print("HIPLOAD", sys.argv[2], "| one foot loaded, target - encoder [deg]:", " | ".join(out))
