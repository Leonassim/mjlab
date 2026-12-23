"""impact.py N delay_ms: landings of the real logs replayed from 100 ms before contact: ground force, its rise and the leg's give, at the
physics step RHPS1_PHYS_DT, against the foot force sensors (200 Hz). Forces are read at every physics step; saves out/impact_<dt>.npz."""
import os,sys,numpy as np,torch,wmdata as W,replay as P
from build import make
PRE,POST,TH=20,40,40.  # ticks of 5 ms; N
def landings(L,I):
  out=[]
  for n,l in L.items():
    for a,k in enumerate('LR'):
      f,g=l['f'+k][:,5],l['f'+'RL'[a]][:,5]; up=f>TH
      for i in np.where(up[1:]&~up[:-1])[0]+1:
        if i<PRE+80 or i+POST+2>len(f) or not l['mv'][i-PRE-10:i+POST].all(): continue
        if f[i-PRE:i].max()>TH or g[i-PRE]<350 or f[i:i+20].max()<200: continue
        tau,b,R=I(l,i-PRE)
        if np.abs(b[:3]).max()<100 and np.abs(b[3:5]).max()<45: out.append((n,i-PRE,tau,R,a))
  return out
def rungrid(S,H,sens,ref,put,ft,hist):
  """Physics step that does not divide the log's 5 ms (4 ms): same test on a time grid, forces averaged back over 5 ms by impulse."""
  r,e=S.r,S.e; h=e.physics_dt; n0=int(round(hist/W.FS/h)); F,V,E,T=[],[],[],[0.]
  for n in range(n0+int(np.ceil(H/W.FS/h-1e-6))):
    r.set_joint_position_target(ref[:,min(int((hist/W.FS+(n-n0)*h)*W.FS+1e-6),hist+H-1)].clone()); e.scene.write_data_to_sim()
    if n<n0: e.scene.update(dt=h); put(); S.prime(); continue
    V.append(r.data.body_link_lin_vel_w[:,ft,2].numpy().copy()); e.sim.step(); e.scene.update(dt=h); T.append((n-n0+1)*h)
    F.append(sens.data.force.reshape(S.n,2,-1,3).sum(2)[...,2].abs().numpy().copy()); E.append((r.data.joint_pos+S.deflection())[:,S.leg].numpy().copy())
  g=np.arange(H+1)/W.FS; at=lambda x,y,t:np.apply_along_axis(lambda c:np.interp(t,x,c),0,np.stack(y)).swapaxes(0,1)
  C=[np.zeros_like(F[0])]+list(np.cumsum(np.stack(F)*h,0)); return np.diff(at(T,C,g),axis=1)*W.FS,at(T[:-1],V,g[:-1]),at(T[1:],E,g[1:]),1
def run(S,H,sens):
  r,e=S.r,S.e; N=S.n; hist=12; r.reset(); o=e.scene.env_origins; rp=S.root.clone(); rp[:,:3]+=o
  def put(): r.write_root_state_to_sim(torch.cat([rp,S.vel],1)); r.write_joint_state_to_sim(S.Q,S.V); e.sim.forward()
  ref=torch.tensor(np.stack([S.L[w[0]]['ref'][w[1]-hist:w[1]+H+1] for w in S.ws]),dtype=torch.float32)
  put(); F,V,E=[],[],[]; sub=int(round(1/W.FS/e.physics_dt)); ft=[next(i for i,b in enumerate(r.body_names) if b.endswith(x)) for x in ('L_ANKLE_P_LINK','R_ANKLE_P_LINK')]
  if abs(sub*e.physics_dt*W.FS-1)>1e-6: return rungrid(S,H,sens,ref,put,ft,hist)
  for k in range(hist+H):
    for _ in range(sub):
      r.set_joint_position_target(ref[:,k].clone()); e.scene.write_data_to_sim()
      if k<hist: e.scene.update(dt=e.physics_dt); put(); S.prime()
      else:
        V.append(r.data.body_link_lin_vel_w[:,ft,2].clone()); e.sim.step(); e.scene.update(dt=e.physics_dt); F.append(sens.data.force.reshape(N,2,-1,3).sum(2)[...,2].abs().clone())
    if k>=hist: E.append((r.data.joint_pos+S.deflection())[:,S.leg].clone())
  return torch.stack(F,1).numpy(),torch.stack(V,1).numpy(),torch.stack(E,1).numpy(),sub
N,delay=int(sys.argv[1]),int(sys.argv[2]); v=lambda x:f'{x},{x}'
e=make(N,delay_ms=delay,threads=3,RHPS1_SERIES_K_ANKLE_R=v(P.KAR),RHPS1_SERIES_K_ANKLE_P=v(P.KAP),RHPS1_SERIES_K_CROTCH_R=v(P.KH),RHPS1_SERIES_K_CROTCH_P=v(P.KH))
jn=e.scene["robot"].joint_names; L=W.load(jn); I=W.Inv(e.sim.mj_model,jn); P.calibrate(L,I,list(jn)); S=P.Sim(e,L,I); H=PRE+POST
m=e.sim.mj_model; ws=landings(L,I); print("landings",len(ws)); ws=[ws[j] for j in np.random.default_rng(0).permutation(len(ws))[:N]]; assert len(ws)==N
g=[i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.endswith('ANKLE_P_LINK') and m.geom_contype[i]+m.geom_conaffinity[i]>0]
print("foot geoms",len(g),"solref",m.geom_solref[g[0]],"solimp",m.geom_solimp[g[0]],"dt",m.opt.timestep,"armature",{j.split('/')[-1]:round(float(m.dof_armature[I.va[list(jn).index(j)]]),3) for j in jn if j.split('/')[-1].startswith('L_')} )
S.init([w[:4] for w in ws]); A=e.sim.model.dof_armature; A=A.numpy() if hasattr(A,"numpy") else np.asarray(A); print("runtime armature",{j.split("/")[-1]:round(float(np.atleast_2d(A)[0][I.va[list(jn).index(j)]]),3) for j in jn if j.split("/")[-1].startswith("L_")}); F,V,E,sub=run(S,H,e.scene["feet_ground_contact"])
real=np.stack([np.stack([S.L[w[0]]['f'+k][w[1]+1:w[1]+H+1,5] for k in 'LR'],1) for w in ws]); q=S.real(H).numpy()[...,:12]
np.savez(f"logs/wm/out/impact_{m.opt.timestep*1e3:g}{os.environ.get(chr(84)+chr(65)+chr(71),str())}.npz",F=F,V=V,E=E,sub=sub,real=real,q=q,foot=np.array([w[4] for w in ws]),ref=np.stack([S.L[w[0]]['ref'][w[1]+1:w[1]+H+1][:,S.leg] for w in ws]),test=np.array([S.L[w[0]]['test'] for w in ws]))
