"""flex.py: hidden flexibility from the real logs: tilt of the loaded sole by the encoders + IMU (0 if rigid) against joint torques."""
import numpy as np; from build import make; import wmdata as W
e=make(1); jn=list(e.scene["robot"].joint_names); L=W.load(jn); I=W.Inv(e.sim.mj_model,jn)
X={('roll',s):[] for s in 'LR'}|{('pitch',s):[] for s in 'LR'}; Y={k:[] for k in X}; T={k:[] for k in X}
for n,l in L.items():
  for i in np.where(l['mv'])[0][60::5]:
    for s,o in ('LR','RL'):
      if l['f'+s][i,5]>400 and l['f'+o][i,5]<60:
        tau,b,R=I(l,i)
        if np.abs(b[:3]).max()>80 or np.abs(b[3:5]).max()>40: continue
        Rf=I.d.xmat[I.f[s]].reshape(3,3); t=lambda j:tau[jn.index(f'{s}_{j}')]; k=n[:13]
        g=lambda j:l['qd'][i][jn.index(f'{s}_{j}')]
        Y['roll',s].append(np.degrees(np.arctan2(Rf[2,1],Rf[2,2]))); X['roll',s].append([t('CROTCH_R'),t('ANKLE_R')]); Y['pitch',s].append(np.degrees(-np.arcsin(Rf[2,0]))); X['pitch',s].append([t('CROTCH_P')+0*t('KNEE_P'),t('KNEE_P'),t('ANKLE_P')])
        T['roll',s].append((n,l['test'])); T['pitch',s].append((n,l['test']))
for k in X:
  x,y,te=np.array(X[k]),np.array(Y[k]),np.array([t[1] for t in T[k]]); nm=np.array([t[0] for t in T[k]]); D=(nm[:,None]==np.unique(nm)[None]).astype(float)  # one offset per log
  A=np.c_[x,D]; a=~te; c=np.linalg.lstsq(A[a],y[a],rcond=None)[0]; nj=x.shape[1]; yc=y-np.array([np.mean(y[nm==m]) for m in nm]); xc=x-np.array([x[nm==m].mean(0) for m in nm]); r=yc-xc@c[:nj]
  R2=lambda m:1-r[m].var()/yc[m].var() if m.sum()>30 else np.nan
  print(k,'n',len(y),'tilt std %.2f'%yc.std(),'torque std',xc.std(0).round(1),'compliance deg/(100Nm)',(100*c[:nj]).round(2),'-> k',(np.degrees(1)/c[:nj]).round(0),'R2 fit %.2f test %.2f'%(R2(a),R2(te)),'offsets',dict(zip([m[5:13] for m in np.unique(nm)],[round(np.mean(y[nm==m]-x[nm==m]@c[:nj]),1) for m in np.unique(nm)])))
