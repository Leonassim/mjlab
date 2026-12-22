import numpy as np; from build import make; import wmdata as W
e=make(1); jn=e.scene["robot"].joint_names; L=W.load(jn); I=W.Inv(e.sim.mj_model,jn); print("mass",I.mass)
for n,l in L.items():
  i=np.where(l['mv'])[0]; i=i[(i>50)][::20]; r=np.array([I(l,k)[1] for k in i]); tl=[]
  for k in i:
    I(l,k)
    for s in 'LR':
      if l['f'+s][k,5]>350: R=I.d.xmat[I.f[s]].reshape(3,3); tl.append((np.degrees(np.arctan2(R[2,1],R[2,2])),np.degrees(-np.arcsin(R[2,0]))))
  tl=np.array(tl); print(n[:19],'test' if l['test'] else 'fit ','weight from feet %.0f N'%((l['fL'][i,5]+l['fR'][i,5]).mean()),'| unexplained force med xyz',np.median(r[:,:3],0).round(0),'rms',r[:,:3].std(0).round(0),'moment med',np.median(r[:,3:],0).round(1),'rms',r[:,3:].std(0).round(0),'| stance sole tilt (encoders) roll %.1f+-%.1f pitch %.1f+-%.1f'%(tl[:,0].mean(),tl[:,0].std(),tl[:,1].mean(),tl[:,1].std()),flush=True)
