"""reststat.py <ckpt dir> <ckpt> [label]: does the policy become still after a walk? N robots of the training walk T_GO s, then get no command for T_STOP s (deterministic, no push).

Prints, over the first (1.5 to 5.5 s after the stop) and the last 4 s: speed of the leg joints (rms, deg/s), the frequency where they move most, the share of robots above 3 deg/s, and what each reward pays there.
Run it as budget.py: GATE_ENV=recipe bash scripts/stairs/probe.sh reststat.py avgpsk37000 model_37000.pt
"""
import os
import re

import numpy as np

src = open("scripts/stairs/budget.py").read()
src = src.replace('"RHPS1_STAIRS_PAUSE_P", "RHPS1_STAIRS_STAIR_PAUSE_P",', "")  # with these at 0 the stop rewards are off
src = src.replace("cfg.curriculum = {}", "cfg.curriculum = {}; [cfg.events.pop(k) for k in list(cfg.events) if 'push' in k or 'lean' in k]")
exec(compile(src[: src.index("acc = {k: []")], "budget", "exec"))
T_GO, T_STOP = float(os.environ.get("T_GO", "5")), float(os.environ.get("T_STOP", "8"))
rob = u.scene["robot"]
legs = [i for i, n in enumerate(rob.joint_names) if re.search("CROTCH|KNEE|ANKLE", n)]
V, R, W0, alive = [], [], [], torch.ones(N, dtype=torch.bool)
for k in range(int((T_GO + T_STOP) / dt)):
  if k >= int(T_GO / dt):  # at every step: a new sequence is drawn now and then
    st.seg_cmd[:], st.seg_end[:] = 0.0, 10**9
  with torch.no_grad():
    obs, _, _, _ = env.step(pol(obs))
  alive &= ~u.termination_manager.terminated.cpu()
  if k * dt >= T_GO + 1.5:
    V.append(rob.data.joint_vel[:, legs].cpu().numpy() * 57.3)
    R.append(rm._step_reward.cpu().numpy())
    W0.append(rob.data.root_link_ang_vel_b.cpu().numpy() * 57.3)
V, R, W0, al, n4 = np.stack(V), np.stack(R), np.stack(W0), alive.numpy(), int(4 / dt)
print(f"REST {label} CMD={CMD} | alive {al.sum()}/{N}")
for name, a in (("first 4 s", slice(0, n4)), ("last 4 s", slice(-n4, None))):
  v, w = V[a], W0[a]
  rms, f = np.sqrt((v**2).mean((0, 2))), np.fft.rfftfreq(n4, dt)
  P = np.abs(np.fft.rfft((w[:, :, 1] - w[:, :, 1].mean(0)) * np.hanning(n4)[:, None], axis=0)); P[f < 0.4] = 0
  j, pk = np.sqrt((v[:, al] ** 2).mean((0, 1))), f[P.argmax(0)]
  print(f"  {name}: legs rms {np.median(rms[al]):.1f} deg/s (worst {rms[al].max():.1f}), above 3 deg/s: {(rms[al] > 3).sum()} | trunk pitch {np.median(w[:, al, 1].std(0)):.1f} (worst {w[:, al, 1].std(0).max():.1f}) deg/s at {np.median(pk[al]):.1f} Hz | "
        + " ".join(f"{rob.joint_names[legs[i]]} {j[i]:.1f}" for i in np.argsort(-j)[:5]))
m = R[-n4:, al].mean((0, 1))
print("  pays /s: " + " ".join(f"{names[i]} {m[i]:+.2f}" for i in np.argsort(-np.abs(m))[:14]))
