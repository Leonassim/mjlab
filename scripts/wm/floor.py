"""floor.py: pelvis error a perfect simulator would still show: same simulator, start state off by the sensors' own accuracy."""
import numpy as np,torch,wmdata as W,replay as P
from build import make
N=192; v=lambda x:f'{x},{x}'; e=make(N,delay_ms=10,threads=12,RHPS1_SERIES_K_ANKLE_R=v(900),RHPS1_SERIES_K_ANKLE_P=v(1400),RHPS1_SERIES_K_CROTCH_R=v(7000),RHPS1_SERIES_K_CROTCH_P=v(7000))
jn=list(e.scene["robot"].joint_names); L=W.load(jn); I=W.Inv(e.sim.mj_model,jn); P.calibrate(L,I,jn); S=P.Sim(e,L,I); ws=P.windows(L,I,'test',100,15); ws=[ws[j] for j in np.random.default_rng(1).permutation(len(ws))[:N]]
f=lambda d,k:torch.rad2deg(d[:,k,12:14]).pow(2).mean().sqrt().item(); torch.manual_seed(0)
S.init(ws); a=S.run(100); re=S.real(100); print("ROW sim vs robot",[round(f(a[...,:17]-re,k),2) for k in (9,19,49,99)])
b=S.run(100); print("ROW same start twice",[round(f(b-a,k),2) for k in (9,19,49,99)])
for sv,st in ((0.02,0.),(0.,0.3),(0.02,0.3),(0.04,0.5)):
  S.init(ws); S.vel[:,:2]+=sv*torch.randn(N,2); t=torch.deg2rad(torch.tensor(st))*torch.randn(N,2)/2; q=S.root[:,3:7]; w,x,y,z=q.unbind(1); dx,dy=t.unbind(1)
  S.root[:,3:7]=torch.nn.functional.normalize(torch.stack([w-x*dx-y*dy,x+w*dx-z*dy,y+w*dy+z*dx,z+x*dy-y*dx],1),dim=1)
  b=S.run(100); print(f"ROW start off by {sv*100:.0f} cm/s, {st} deg",[round(f(b-a,k),2) for k in (9,19,49,99)])
d=torch.rad2deg(a[:,99,12:14]-re[:,99,12:14]); print("ROW mean error roll/pitch",d.mean(0).numpy().round(2),"std",d.std(0).numpy().round(2))
