"""rest_push_rewards.py <model.pt>: rest_push_probe.py with what each reward pays per second, at rest and in the 1.5 s after the push, for the robots that hold, that step and that fall. V="0.4,0.5" = speeds."""
import os, sys, math, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
T = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; V = [float(x) for x in os.environ.get("V", "0.2,0.25,0.3,0.4,0.5,0.6").split(",")]
c = load_env_cfg(T); c.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; c.scene.num_envs = 4 * len(V); c.events.pop("push_robot", None)
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(c, device="cpu"), clip_actions=12.0); r = load_runner_cls(T)(env, asdict(load_rl_cfg(T)), device="cpu")
r.load(sys.argv[1], load_cfg={"actor": True}, strict=True, map_location="cpu"); pol = r.get_inference_policy(device="cpu"); u = env.unwrapped; st = u._stairs; rob = u.scene["robot"]
n = u.num_envs; d = torch.arange(n) % 4; v = torch.tensor(V)[torch.arange(n) // 4]; a = d * math.pi / 2; obs = env.get_observations()
dt = u.step_dt; hold = int(st.hold_end.max()) if torch.is_tensor(st.hold_end) else int(st.hold_end); k0 = hold + int(1.0 / dt); fell = torch.full((n,), 9.0); early = torch.zeros(n, dtype=torch.bool); lift = torch.zeros(n); tilt = torch.zeros(n)
from mjlab.tasks.tracking.config.rhps1.stairs import _mark_push
rm=u.reward_manager; NM=list(rm.active_terms); M=int(1.5/dt); REC=torch.zeros(M,n,len(NM)); TI=torch.zeros(M,n); B=torch.zeros(len(NM))
for i in range(k0 + int(3 / dt)):
  if i == k0:
    w = rob.data.root_link_vel_w.clone(); z0 = rob.data.body_link_pos_w[:, st.foot_ids, 2].clone()
    q = rob.data.root_link_quat_w; a = a + torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))  # front = where the robot faces
    w[:, 0] += v * torch.cos(a); w[:, 1] += v * torch.sin(a); rob.write_root_link_velocity_to_sim(w); _mark_push(u, slice(None))
  with torch.no_grad(): obs, _, _, _ = env.step(pol(obs))
  tm = u.termination_manager.terminated; R=rm._step_reward.cpu().clone()
  if k0-50<=i<k0: B+=R.mean(0)/50
  if k0<=i<k0+M: REC[i-k0]=R; TI[i-k0]=torch.rad2deg(torch.acos((-rob.data.projected_gravity_b[:,2]).clamp(-1,1)))
  if i < k0: early |= tm
  else:
    fell = torch.where(tm & (fell > 8), torch.tensor((i - k0) * dt), fell); up = (rob.data.body_link_pos_w[:, st.foot_ids, 2] - z0).max(-1).values
    lift = torch.where(fell > 8, torch.maximum(lift, up), lift); tilt = torch.where(fell > 8, torch.maximum(tilt, torch.rad2deg(torch.acos((-rob.data.projected_gravity_b[:, 2]).clamp(-1, 1)))), tilt)
print(f"PROBE pushed {k0*dt:.1f} s after the start, commands {float(st.ocmd.abs().sum()):.1f}, fell before the push {int(early.sum())}")
for j, s in enumerate(V):
  print(f"PROBE {s:.2f} m/s | " + " | ".join(f"{nm} {'falls %.1fs' % fell[4*j+k] if fell[4*j+k] < 8 else 'holds     '} foot up {100*lift[4*j+k]:4.1f} cm, tilt {tilt[4*j+k]:3.0f}" for k, nm in enumerate(("front", "left", "back", "right"))))

f=fell<8; st_=(~f)&(lift>.04); hd=(~f)&(lift<=.04)
tt=torch.arange(M)[:,None]*dt; ok=(tt<fell[None])
G={"held, no step":hd,"held, stepped":st_,"fell":f}
print("RATE groups "+", ".join(f"{k} {int(g.sum())}" for k,g in G.items())+" | stepped dirs/speeds "+" ".join(f"{('F','L','B','R')[int(d[j])]}{float(v[j]):.2f}" for j in st_.nonzero().flatten().tolist())+" | fell "+" ".join(f"{('F','L','B','R')[int(d[j])]}{float(v[j]):.2f}" for j in f.nonzero().flatten().tolist()))
X={k:(REC*ok[...,None])[:,g].sum((0,1))/ok[:,g].sum().clamp(min=1) for k,g in G.items()}
print("RATE total without fall_cost: rest %+.1f/s | "%(B.sum())+" | ".join(f"{k} {float(x.sum()-x[NM.index('stairs_fall_cost')]):+.1f}/s" for k,x in X.items()))
for j in sorted(range(len(NM)), key=lambda j:-max(abs(float(x[j]-B[j])) for x in X.values())):
  if max(abs(float(x[j]-B[j])) for x in X.values())>.4: print(f"RATE {NM[j]:24s} rest {B[j]:+7.2f} | "+" | ".join(f"{k} {x[j]:+7.2f}" for k,x in X.items()))
