"""impact_sum.py [suffix ...]: landings of impact.py: simulated ground force per physics step against the robot's foot sensors.
All read at 200 Hz like the robot, except 'raw peak' (every physics step). Medians over the landings; times from first contact."""
import sys,glob,os,numpy as np
def feats(f,q,ref,foot):  # f (N,T,2) at 200 Hz
  o=[]
  for w in range(len(f)):
    x=f[w,:,foot[w]]; on=np.where((x[10:-22]>40))[0]
    if not len(on): o.append([np.nan]*6); continue
    i=on[0]+10; s=x[i:i+20]; j=int(foot[w])*6; e=np.degrees(q[w,i:i+20,j:j+6]-ref[w,i:i+20,j:j+6]); e=e-e[0]
    o.append([s.max(),np.argmax(s)*5,np.diff(np.r_[x[i-1],s]).max(),s[:10].mean(),np.abs(e[:,3]).max(),np.abs(e[:,5]).max()])
  return np.array(o)
H=["peak N","t peak ms","rise N/5ms","mean 50ms N","knee give deg","ankle give deg"]
fs=sorted(glob.glob("logs/wm/out/impact_*.npz"),key=lambda p:(os.path.basename(p)[7:-4].partition("_")[2],float(os.path.basename(p)[7:-4].split("_")[0])))
z=np.load(fs[0]); R=feats(z["real"],z["q"],z["ref"],z["foot"]); ok=~np.isnan(R[:,0])
print(f"{'':18s}"+" ".join(f"{h:>15s}" for h in H)+f"{'raw peak N':>12s}{'vz m/s':>8s}{'vs robot N':>11s}")
print(f"{'ROBOT':18s}"+" ".join(f"{np.nanmedian(c):7.1f}/{np.nanpercentile(c,90):7.1f}" for c in R.T))
for p in fs:
  z=np.load(p); s=int(z["sub"]); F=z["F"]; N=len(F)
  if N!=len(R): continue  # a smoke test left behind
  A=F.reshape(N,-1,s,2); f=A.mean(2); X=feats(f,z["E"],z["ref"],z["foot"]); idx=np.arange(N); G=F[idx,:,z["foot"]]
  raw=G[:,int(10*s):].max(1); V=z["V"][idx,:,z["foot"]]; i=np.argmax(G[:,10*s:]>40,1)+10*s; vz=V[idx,np.maximum(i-1,0)]
  bad=~np.isfinite(F).all((1,2)); print(f"{os.path.basename(p)[7:-4]+' ms':18s}"+" ".join(f"{np.nanmedian(c):7.1f}/{np.nanpercentile(c,90):7.1f}" for c in X.T)+f"{np.nanmedian(raw):12.0f}{np.nanmedian(vz):8.2f}{np.sqrt(np.nanmedian((X[:,0]-R[:,0])**2)):11.0f}"+(f"  NaN {bad.sum()}" if bad.any() else ""))
