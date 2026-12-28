"""exmj.py <ckpt dir> <ckpt> <label>: the actions recorded in an mc_mujoco excitation run (EX=log.npz: A at 50 Hz), sent to N training robots; saves what the policy would see. Run it as budget.py (probe.sh)."""
import os
import numpy as np
src = open("scripts/stairs/budget.py").read()
src = src.replace('"RHPS1_STAIRS_PAUSE_P", "RHPS1_STAIRS_STAIR_PAUSE_P",', "")
src = src.replace("cfg.curriculum = {}", "cfg.curriculum = {}; [cfg.events.pop(k) for k in list(cfg.events) if 'push' in k or 'lean' in k]; cfg.observations['actor'].enable_corruption = False")
exec(compile(src[: src.index("acc = {k: []")], "budget", "exec"))
A = torch.tensor(np.load(os.environ["EX"])["A"], device=u.device, dtype=torch.float32); O, X = [], []
for k in range(int(3 / dt) + len(A)):
  st.seg_cmd[:], st.seg_end[:] = 0.0, 10**9
  a = torch.zeros(u.num_envs, A.shape[1], device=u.device) if k * dt < 3 else A[k - int(3 / dt)].expand(u.num_envs, -1)
  o = obs["actor"].cpu().numpy(); O.append(np.concatenate([o[:, 27:30], o[:, 57:60], o[:, 87:90], o[:, 360:390], o[:, 660:690]], 1)); X.append(a.cpu().numpy())
  with torch.no_grad(): obs, _, _, _ = env.step(a)
np.savez(os.environ["OUT"], O=np.stack(O), A=np.stack(X), dt=dt); print("EXMJ", label, np.stack(O).shape, "falls", int(u.termination_manager.terminated.sum()))
