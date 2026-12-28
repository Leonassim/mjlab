"""obsrec.py <ckpt dir> <ckpt> [label]: what the policy receives and sends during the rest after a walk, newest instant of each term, 50 Hz, N robots, to OUT.npz (compare with RL_currentObservation of an mc_mujoco log).
Run it as budget.py (probe.sh). NOISE=0 removes the sensor noise."""
import os

import numpy as np

src = open("scripts/stairs/budget.py").read()
src = src.replace('"RHPS1_STAIRS_PAUSE_P", "RHPS1_STAIRS_STAIR_PAUSE_P",', "")
src = src.replace("cfg.curriculum = {}", "cfg.curriculum = {}; [cfg.events.pop(k) for k in list(cfg.events) if 'push' in k or 'lean' in k]"
                  + ("; cfg.observations['actor'].enable_corruption = False" if os.environ.get("NOISE", "1") == "0" else ""))
exec(compile(src[: src.index("acc = {k: []")], "budget", "exec"))
T_GO, T_STOP = 5.0, float(os.environ.get("T_STOP", "16"))
rob, O, A, TRUE = u.scene["robot"], [], [], []
for k in range(int((T_GO + T_STOP) / dt)):
  if k * dt >= T_GO:
    st.seg_cmd[:], st.seg_end[:] = 0.0, 10**9
  with torch.no_grad():
    a = pol(obs)
    if k * dt >= float(os.environ.get("T_REC", T_GO + 1.5)):
      o = obs["actor"].cpu().numpy(); O.append(np.concatenate([o[:, 27:30], o[:, 57:60], o[:, 87:90], o[:, 360:390], o[:, 660:690]], 1)); A.append(a.cpu().numpy())
      TRUE.append(np.concatenate([rob.data.root_link_lin_vel_b.cpu().numpy(), rob.data.root_link_ang_vel_b.cpu().numpy(), rob.data.joint_pos.cpu().numpy()], 1))
    obs, _, _, _ = env.step(a)
np.savez(os.environ["OUT"], O=np.stack(O), A=np.stack(A), TRUE=np.stack(TRUE), dt=dt, joints=np.array(rob.joint_names), alive=(~u.termination_manager.terminated).cpu().numpy())
print("OBSREC", label, np.stack(O).shape, "alive", int((~u.termination_manager.terminated).sum()))
