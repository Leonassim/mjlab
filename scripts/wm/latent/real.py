"""real.py <out folder> <log.bin ...>: the robot's logs at 50 Hz with what the memory network reads: the policy's 126 body inputs, the leg encoders, the
vertical force of each foot, the armed flag, the command. Run with the system python (mc_log_ui)."""
import os, sys
import numpy as np, mc_log_ui
LEGS = [f"{s}_{j}" for s in "LR" for j in ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")]
MC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mc_order.txt")).read().split()
C = "NewRLQPController_"
for f in sys.argv[2:]:
  l = mc_log_ui.read_log(f); n = len(l["t"]); t = np.arange(n) * 0.005; k = slice(0, n, 4)
  g = lambda c: np.nan_to_num(np.asarray(l[c], dtype=np.float32))
  if C + "RL_currentObservation_125" not in l: print("no 126 inputs:", f); continue
  x = np.stack([g(f"{C}RL_currentObservation_{i}")[k] for i in range(126)], 1)
  a = np.stack([g(f"{C}RL_currentAction_{i}")[k] for i in range(30)], 1)
  q = np.stack([g(f"qIn_{MC.index(j)}")[k] for j in LEGS], 1)
  o = os.path.join(sys.argv[1], os.path.basename(f)[-23:-4] + ".npz")
  np.savez(o, t=t[k], x=x, q=q, fz=np.stack([g(f"{s}FootForceSensor_fz")[k] for s in ("Left", "Right")], 1), armed=np.abs(a).sum(1) > 0,
           cmd=np.stack([g(f"{C}velCmd_{c}")[k] for c in "xyz"], 1))
  print("saved", o, f"{len(x) / 50:.0f} s, armed {(np.abs(a).sum(1) > 0).sum() / 50:.0f} s, moving {(np.abs(np.stack([g(f'{C}velCmd_{c}')[k] for c in 'xyz'], 1)).sum(1) > .01).sum() / 50:.0f} s", flush=True)
