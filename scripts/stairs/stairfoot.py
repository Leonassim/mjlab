"""stairfoot.py <log.bin> <label>: foot placement on the stairs of an mc_mujoco_stairs.sh run, one EDGE line.
Geometry from SF_H (riser), SF_T (tread, 0.27), RLQP_STAIRS_GAP (0.30), RLQP_STAIRS_YAW_DEG (0); 3 steps, 1.6 m platform.
Per landing on a tread, 0.1 s after touchdown: nose = sole margin back from the nosing it would fall off (< 0 overhangs),
riser = gap from toe/heel to the next riser up. straddling = sole across a nosing (heel and toe on two levels)."""
import sys, os, numpy as np
from pathlib import Path
src = Path(__file__).with_name("walk_metrics.py").read_text()
exec(compile(src[:src.index("\ndef bands(")], "wm", "exec"))
H = float(os.environ["SF_H"]); T = float(os.environ.get("SF_T", 0.27)); N, P = 3, 1.6
G = float(os.environ.get("RLQP_STAIRS_GAP", 0.30)); psi = np.radians(float(os.environ.get("RLQP_STAIRS_YAW_DEG", 0)))
D = G + P / 2 + (N - 1) * T; c0 = D * np.array([np.cos(psi), np.sin(psi)]); cs, sn = np.cos(psi), np.sin(psi)
PTS = np.array([(-0.1025, 0.0, -0.10), (0.1325, 0.0, -0.10), (-0.1025, 0.06, -0.10), (0.1325, -0.06, -0.10),
                (-0.1025, -0.06, -0.10), (0.1325, 0.06, -0.10)])
nose, riser = [], []
land = straddle = 0
for j in (0, 1):
  for k in range(int(0.3 * fs), end - int(0.15 * fs)):
    if not (F[k, j] >= 60 and F[k - 1, j] < 60 and (F[k - int(0.08 * fs):k - 1, j] < 30).all()):
      continue
    i = k + int(0.1 * fs)
    w = fp[i, j] + PTS @ fR[i, j].T
    dx, dy = w[:, 0] - c0[0], w[:, 1] - c0[1]
    d = np.maximum(np.abs(cs * dx + sn * dy), np.abs(-sn * dx + cs * dy))
    land += 1
    if np.ptp(w[:, 2]) > max(0.5 * H, 0.012): straddle += 1; continue  # sole across a nosing: heel and toe on two levels
    zr = w[:, 2].min() / H; lv = int(round(zr))
    if lv < 1 or lv > N or abs(zr - lv) > 0.3: continue
    e_out = P / 2 + (N - lv) * T
    nose.append(100 * (e_out - d.max()))
    if lv < N: riser.append(100 * (d.min() - (e_out - T)))
nose, riser = np.array(nose), np.array(riser)
f = lambda a, q: f"{np.percentile(a, q):+.1f}" if len(a) else "  nan"
print(f"EDGE {lab}: landings {land}, straddling a nosing {straddle} | on treads {len(nose)}: nose margin min {f(nose, 0)} p10 {f(nose, 10)} med {f(nose, 50)} cm, <2 cm {int((nose < 2).sum())}"
      f" | riser gap min {f(riser, 0)} med {f(riser, 50)} cm")
