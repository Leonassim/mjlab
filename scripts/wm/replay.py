"""replay.py: open-loop replay of the real joint targets in the simulator from real states; error against the robot.
Outputs simulated encoders (motor side), pelvis roll/pitch and rates. residual(k, obs)->dq is added to the targets."""
import os,numpy as np,torch,mujoco,wmdata as W
LEG=["CROTCH_Y","CROTCH_R","CROTCH_P","KNEE_P","ANKLE_R","ANKLE_P"]
KAR,KAP,KH=(float(x) for x in os.environ.get('WMK','900,1400,7000').split(','))  # ankle roll, ankle pitch, hips
KS=dict(CROTCH_Y=2200.,CROTCH_R=KH,CROTCH_P=KH,ANKLE_R=KAR,ANKLE_P=KAP,KNEE_P=float(os.environ.get('WMKNEE','inf')))
def windows(L,I,which,H,stride,mode='mv',fmax=100.,mmax=45.):
  out=[]
  for n,l in L.items():
    if l['test']!=(which=='test'): continue
    ok=l['mv'] if mode=='mv' else (l['armed']&~l['mv'])
    for i in range(60,len(l['t'])-H-1,stride):
      if not (ok[i-10:i+H].all() and l['armed'][i-10:i+H].all()): continue
      if l['fL'][i,5]+l['fR'][i,5]<350: continue
      tau,b,R=I(l,i)
      if np.abs(b[:3]).max()<fmax and np.abs(b[3:5]).max()<mmax: out.append((n,i,tau,R))
  return out
def calibrate(L,I,jn):
  """Per log and foot: constant sole tilt left once the springs are accounted for (encoder / IMU zeros), taken off the ankles."""
  k=np.array([next((v for a,v in KS.items() if j.endswith(a)),np.inf) for j in jn])
  for n,l in L.items():
    idx=np.where(l['mv'])[0]
    for s,o in ('LR','RL'):
      t=[]
      for i in idx[60::10]:
        if l['f'+s][i,5]>400 and l['f'+o][i,5]<60:
          tau,b,R=I(l,i)
          if np.abs(b[:3]).max()>80: continue
          I.d.qpos[I.qa]=l['q'][i]-np.clip(tau,-90,90)/k; mujoco.mj_kinematics(I.m,I.d); Rf=I.d.xmat[I.f[s]].reshape(3,3); t.append([np.arctan2(Rf[2,1],Rf[2,2]),-np.arcsin(Rf[2,0])])
      b=np.median(t,0) if len(t)>10 else np.zeros(2); print("  zero",n[:13],s,len(t),np.degrees(b).round(1),"spread",np.degrees(np.std(t,0)).round(1) if len(t) else "")
      l.setdefault('off',np.zeros(len(jn)))
      for a,x in zip(('ANKLE_R','ANKLE_P'),b): l['off'][jn.index(f'{s}_{a}')]=x
  for l in L.values(): l['q']=l['q']-l['off']; l['ref']=l['ref']-l['off']
class Sim:
  def __init__(s,env,L,I):
    s.e,s.L,s.I=env,L,I; s.r=env.scene["robot"]; s.jn=list(s.r.joint_names); s.n=env.num_envs
    s.k=np.array([next((v for a,v in KS.items() if j.endswith(a)),np.inf) for j in s.jn])
    s.leg=[s.jn.index(f"{a}_{j}") for a in "LR" for j in LEG]
  def init(s,ws,comp=True):
    I,L=s.I,s.L; m,d=I.m,I.d; N=s.n; root=np.zeros((N,7)); vel=np.zeros((N,6)); Q=np.zeros((N,len(s.jn))); V=np.zeros_like(Q); s.tilt=np.full((N,2,2),np.nan)
    for w in range(N):
      n,i,tau,R=ws[w%len(ws)]; l=L[n]; q=l['q'][i]-(np.clip(tau,-90,90)/s.k if comp else 0); qd=l['qd'][i]
      d.qpos[:3]=0; mujoco.mju_mat2Quat(d.qpos[3:7],R.ravel()); d.qpos[I.qa]=q; d.qvel[:]=0; d.qvel[3:6]=l['gyr'][i]; d.qvel[I.va]=qd; mujoco.mj_forward(m,d)
      z=[];v=[];wt=[]
      for a,k in enumerate('LR'):
        b=I.f[k]; Rf=d.xmat[b].reshape(3,3); c=min(max(l['f'+k][i,5],0),600.); J=np.zeros((3,m.nv)); p=d.xpos[b]+Rf@[0,0,-0.1]; mujoco.mj_jac(m,d,J,None,p,b)
        z.append(min((d.xpos[b]+Rf@[x,y,-0.1])[2] for x in(-.1025,.1325) for y in(-.05,.05))); v.append(J@d.qvel); wt.append(c)
        if c>300: s.tilt[w,a]=np.degrees([np.arctan2(Rf[2,1],Rf[2,2]),-np.arcsin(Rf[2,0])])
      wt=np.array(wt); a=int(np.argmax(wt)); wn=wt/wt.sum(); root[w,2]=-(z[a] if wn[a]>.7 else np.dot(wn,z)); root[w,3:]=d.qpos[3:7]; vel[w,:3]=-(wn[:,None]*np.array(v)).sum(0); vel[w,3:]=R@l['gyr'][i]; Q[w]=q; V[w]=qd
    s.ws=ws; t=lambda x:torch.tensor(x,dtype=torch.float32); s.root,s.vel,s.Q,s.V=map(t,(root,vel,Q,V))
    s.defl=t(np.array([L[ws[w%len(ws)][0]]['q'][ws[w%len(ws)][1]] for w in range(N)]))-s.Q
  def run(s,H,residual=None):
    r,e=s.r,s.e; N=s.n; hist=12  # 60 ms of real targets primes the command delay line
    r.reset(); o=e.scene.env_origins; rp=s.root.clone(); rp[:,:3]+=o
    def put():
      r.write_root_state_to_sim(torch.cat([rp,s.vel],1)); r.write_joint_state_to_sim(s.Q,s.V); e.sim.forward()
    ref=torch.tensor(np.stack([s.L[s.ws[w%len(s.ws)][0]]['ref'][s.ws[w%len(s.ws)][1]-hist:s.ws[w%len(s.ws)][1]+H+1] for w in range(N)]),dtype=torch.float32)
    put(); out=[]; sub=int(round(1/W.FS/e.physics_dt))
    for k in range(hist+H):
      tgt=ref[:,k].clone()
      if residual is not None and k>=hist: tgt=tgt+residual(k-hist,out,ref,hist,s)
      for _ in range(sub):
        r.set_joint_position_target(tgt); e.scene.write_data_to_sim()
        if k<hist:  # state held at the start while the actuators prime
          e.scene.update(dt=e.physics_dt); put(); s.prime()
        else:
          e.sim.step(); e.scene.update(dt=e.physics_dt)
      if k>=hist:
        q=r.data.root_link_quat_w; w,x,y,z=q.unbind(1); enc=r.data.joint_pos+s.deflection()
        rp_=torch.stack([torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),torch.asin((2*(w*y-z*x)).clamp(-1,1))],1)
        out.append(torch.cat([enc[:,s.leg],rp_,r.data.root_link_ang_vel_b,r.data.root_link_pos_w[:,2:3]],1).clone())
    return torch.stack(out,1)  # (N,H,12+2+3+1)
  def deflection(s): 
    c=s.r._rhps1_cyl; D=s.r._rhps1_deflection.clone(); jid=c.jid; D[:,jid]=(c.qm-s.r.data.joint_pos[:,jid].double()).float(); return D
  def prime(s):  # the motors start where the encoders were
    c=s.r._rhps1_cyl; enc=(s.Q+s.defl).double(); c.qm[:]=enc[:,c.jid]; c.v[:]=s.V.double()[:,c.jid]
  def real(s,H):
    o=[]
    for w in range(s.n):
      n,i,_,_=s.ws[w%len(s.ws)]; l=s.L[n]; sl=slice(i+1,i+H+1); R=np.array([W.R_of(q) for q in l['quat'][sl]])
      o.append(np.concatenate([l['q'][sl][:,s.leg],np.arctan2(R[:,2,1],R[:,2,2])[:,None],-np.arcsin(R[:,2,0])[:,None],l['gyr'][sl]],1))
    return torch.tensor(np.stack(o),dtype=torch.float32)
def report(tag,sim,real,T=(.05,.1,.25,.5)):
  d=torch.rad2deg(sim[...,:17]-real).abs(); f=lambda x:x.pow(2).mean().sqrt().item()
  g={'encoders':slice(0,12),'hipYR':[0,1,6,7],'hipP':[2,8],'knee':[3,9],'ankR':[4,10],'ankP':[5,11],'pelvis r/p':slice(12,14),'gyro':slice(14,17)}
  up=(sim[...,17]-sim[:,:1,17]).abs()<0.12
  print(f"{tag:22s} "+' '.join(f"{t:>6}s" for t in T))
  for k,ix in g.items(): print(f"  {k:12s} deg(/s) "+' '.join(f"{d[:,int(t*200)-1][:,ix].pow(2).mean().sqrt().item():6.2f} " for t in T))
  print("  standing %      "+' '.join(f"{100*up[:,int(t*200)-1].float().mean().item():6.0f} " for t in T),flush=True)
if __name__=="__main__":
  from build import make
  import sys,time
  N,delay=int(sys.argv[1]),int(sys.argv[2]); v=lambda x:f'{x},{x}'; e=make(N,delay_ms=delay,RHPS1_SERIES_K_ANKLE_R=v(KAR),RHPS1_SERIES_K_ANKLE_P=v(KAP),RHPS1_SERIES_K_CROTCH_R=v(KH),RHPS1_SERIES_K_CROTCH_P=v(KH)); jn=e.scene["robot"].joint_names; L=W.load(jn); I=W.Inv(e.sim.mj_model,jn); calibrate(L,I,list(jn)); S=Sim(e,L,I); H=int(sys.argv[3]) if len(sys.argv)>3 else 200
  for which in ('fit','test'):
    ws=windows(L,I,which,H,40); from collections import Counter; print(which,len(ws),"windows",dict(Counter(w[0][:13] for w in ws)))
    if not ws: continue
    ws=[ws[j] for j in np.random.default_rng(0).permutation(len(ws))[:N]]
    S.init(ws); print("  sole tilt at start, with springs: roll/pitch rms",np.sqrt(np.nanmean(S.tilt**2,axis=(0,1))).round(2)); t0=time.time(); o=S.run(H); re=S.real(H); report(f"{which} delay {delay}",o,re); print("  sim s",round(time.time()-t0))
    cmd=torch.cat([re[:,:1].expand(-1,H,-1),torch.zeros(N,H,1)],2); report("  frozen (no model)",cmd,re)
