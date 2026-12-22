"""extract.py: legs, IMU, foot wrenches and commands of the real logs -> data/<name>.npz (200 Hz)."""
import sys,os,glob,re,numpy as np
sys.path.insert(0,os.path.expanduser('~/mjlab-rhps1/scripts/stairs'))
from mc_log_ui import read_log
R=os.path.expanduser('~/logs/rhps1_real/')
for f in sorted(glob.glob(R+'2026-*/mc-control*.bin')):
    n=re.sub(r'.*Controller-|\.bin','',f); d=read_log(f); g=lambda k:np.asarray(d[k],float)
    st=lambda p,ks:np.stack([g(p+str(k)) for k in ks],1)
    T=len(d['t']); q=st('qIn_',range(74)) if 'qIn_0' in d else None
    o=dict(t=g('t'),qIn=q,qOut=st('qOut_',range(74)),alOut=st('alphaOut_',range(74)),tauIn=st('tauIn_',range(74)),
      cur=st('NewRLQPController_joint_current_A_',range(30)),trq=st('NewRLQPController_joint_torque_Nm_',range(30)),
      act=st('NewRLQPController_RL_currentAction_',range(30)),cmd=np.stack([g(k) for k in d if k.startswith('NewRLQPController_velCmd_')],1),
      acc=np.stack([g('Accelerometer_linearAcceleration_'+c) for c in 'xyz'],1),gyr=np.stack([g('Accelerometer_angularVelocity_'+c) for c in 'xyz'],1),
      quat=np.stack([g('Accelerometer_orientation_'+c) for c in 'wxyz'],1),wq=np.stack([g('ff_real_q'+c) for c in 'wxyz'],1),
      fL=np.stack([g('LeftFootForceSensor_'+c) for c in ('cx','cy','cz','fx','fy','fz')],1),fR=np.stack([g('RightFootForceSensor_'+c) for c in ('cx','cy','cz','fx','fy','fz')],1),
      dt=g('perf_LoopDt'),fb=np.stack([g('FloatingBase_position_'+c) for c in 'xyz'],1))
    o={k:np.asarray(v,np.float64 if k=='t' else np.float32) for k,v in o.items()}
    np.savez_compressed(os.path.expanduser(f'~/mjlab-rhps1/logs/wm/data/{n}.npz'),**o)
    armed=(np.abs(o['act']).sum(1)>0); mv=armed&(np.abs(o['cmd']).sum(1)>0)
    print(n,f"{T/200:.0f}s armed {armed.sum()/200:.0f}s moving {mv.sum()/200:.0f}s dt std {np.nanstd(o['dt'][100:]):.4f} mean {np.nanmean(o['dt'][100:]):.3f} fb std {o['fb'].std(0).max():.3f} fz {o['fL'][:,5].max():.0f} acc {np.abs(o['acc']).mean(0).round(1)} curmax {np.nanmax(np.abs(o['cur'])):.1f}",flush=True)
