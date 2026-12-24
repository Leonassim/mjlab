"""build.py: nominal RHPS1 plant of the ob2 recipe on flat ground (CPU), no randomisation, for replays."""
import os
from pathlib import Path
import torch
def make(n, delay_ms=10, threads=6, **ov):
  torch.set_num_threads(threads)
  E=dict(RHPS1_STAIRS="0",RHPS1_ACTION_DELAY_MS=str(delay_ms),RHPS1_CHEST_MASS_ADD="5,5",RHPS1_COM_X_RANGE="-0.037,-0.037",RHPS1_DRIVE_SCALE=os.environ.get("WMSCALE","0.53,0.53"),
    RHPS1_SERIES_DAMP_ANKLE_P="0.01,0.01",RHPS1_SERIES_DAMP_ANKLE_R="0.005,0.005",RHPS1_SERIES_DAMP_CROTCH_P="0.075,0.075",RHPS1_SERIES_DAMP_CROTCH_R="0.075,0.075",
    RHPS1_SERIES_DAMP_CROTCH_Y="0.005,0.005",RHPS1_SERIES_K_ANKLE_P="1400,1400",RHPS1_SERIES_K_ANKLE_R="900,900",RHPS1_SERIES_K_CROTCH_P="7000,7000",
    RHPS1_SERIES_K_CROTCH_R="7000,7000",RHPS1_SERIES_K_CROTCH_Y="2200,2200",CUDA_VISIBLE_DEVICES="")
  E.update({k:str(v) for k,v in ov.items()}); os.environ.update(E)
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  cfg=load_env_cfg("Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start")
  cfg.commands["motion"].motion_file="docs/bwc_motion_v3.npz"
  cfg.scene.num_envs=n
  keep=[k for k in cfg.events if any(s in k.lower() for s in ("com","mass"))]
  print("events",list(cfg.events),"-> kept",keep)
  cfg.events={k:cfg.events[k] for k in keep}
  for a in cfg.scene.entities["robot"].articulation.actuators:
    if delay_ms>0: a.delay_min_lag=a.delay_max_lag
    a.posture_task_stiffness=None; a.posture_velocity_target=False
  env=ManagerBasedRlEnv(cfg,device="cpu"); env.reset(); print("POSTURE",[getattr(a,"_posture_q",None) is not None for a in env.scene["robot"]._actuators])  # the logged targets are already behind the robot's posture task
  return env
if __name__=="__main__":
  e=make(2); r=e.scene["robot"]; print(r.joint_names); print("dt",e.physics_dt,"terrain",type(e.scene.terrain).__name__,"gravity mass",e.sim.mj_model.body_subtreemass[1])
  for a in r._actuators: print(type(a).__name__,a.target_names[:4],len(a.target_names),getattr(a,"_series_k",None) if getattr(a,"_series_k",None) is None else a._series_k[0,:4], "lag", getattr(getattr(a,'cfg',None),'delay_max_lag',None))
  print([k for k in e.event_manager.active_terms.items()] if hasattr(e.event_manager,'active_terms') else '')
  print("qpos",e.sim.data.qpos.shape, r.data.default_joint_pos[0])
