"""fall.py <log.bin> <label> <ref|direct|speed>: why a walk holds or not, from one mc_mujoco log.
QP: how far the QP's output leaves the posture filter that training has (hip roll: the self-collision limits). Feet: where the sole lands against the
capture point (pelvis + speed / omega) and its pitch; negative = too far back, the body falls forward."""
import os,subprocess,sys,tempfile,mujoco,numpy as np
N=["L_CROTCH_Y","L_CROTCH_R","L_CROTCH_P","L_KNEE_P","L_ANKLE_R","L_ANKLE_P","CHEST_Y","CHEST_P","R_CROTCH_Y","R_CROTCH_R","R_CROTCH_P","R_KNEE_P","R_ANKLE_R","R_ANKLE_P","HEAD_Y","HEAD_P"]; C="NewRLQPController_"
with tempfile.TemporaryDirectory() as t:
  subprocess.run(["/usr/bin/python3","-c","""
import sys,numpy as np,mc_log_ui
l=mc_log_ui.read_log(sys.argv[1]); K=("NewRLQPController_ctrl_","NewRLQPController_RL_q_","NewRLQPController_RL_currentAction_","qIn_","FloatingBase_position","FloatingBase_orientation","LeftFootForceSensor_fz","RightFootForceSensor_fz")
np.savez(sys.argv[2],**{k:np.asarray(v,float) for k,v in l.items() if k.startswith(K)})""",sys.argv[1],t+"/l.npz"],check=True,stderr=subprocess.DEVNULL); d=dict(np.load(t+"/l.npz"))
st=lambda b:np.stack([d[f"{b}_{i}"] for i in range(16)],1); direct=sys.argv[3]!="ref"
m=mujoco.MjModel.from_xml_path(os.path.dirname(os.path.abspath(__file__))+"/../../src/mjlab/asset_zoo/robots/RHPS1/xmls/RHPS1main.xml"); dd=mujoco.MjData(m)
adr=[m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)] for n in N]; ft=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b) for b in("L_ANKLE_P_LINK","R_ANKLE_P_LINK")]
q,rq,cq,ca=st("qIn"),st(C+"RL_q"),st(C+"ctrl_q"),st(C+"ctrl_alpha"); P=np.stack([d["FloatingBase_position_"+c] for c in "xyz"],1); Q=np.stack([d["FloatingBase_orientation_"+c] for c in "wxyz"],1); n=len(q)
tilt=np.degrees(np.arccos(np.clip(1-2*(Q[:,1]**2+Q[:,2]**2),-1,1))); fall=int(np.argmax(tilt>25)) if (tilt>25).any() else None; e=fall or n-10; s=int(np.argmax(np.abs(st(C+"RL_currentAction")).sum(1)>0)); a,b=s+200,e-50
if b-a<400: print(f"FALL {sys.argv[2]} fell {(e-s)*.005:.1f} s after arming, too short to read"); sys.exit()
K,z=(5000.,.5**.5) if direct else (1000.,1.); best=None
for dl in range(7):  # the bench's command delay, found by the fit
  r=np.roll(rq,dl,0); x,v=cq[a].copy(),ca[a].copy(); E=[]
  for i in range(a,min(b,a+4000)):
    ac=K*(r[i]-x)-2*z*np.sqrt(K)*v; ac=np.clip(ac,-200,200) if direct else ac; x=x+v*.005+.5*ac*.005**2; v=v+ac*.005; E.append(cq[i+1]-x)
  E=np.degrees(E); w=np.sqrt((E[:,[2,3,5,10,11,13]]**2).mean())
  if best is None or w<best[0]: best=(w,E)
E=best[1]; r=lambda k:np.sqrt((E[:,k]**2).mean())
print(f"QP   {sys.argv[2]} leaves the filter by (deg rms): hip roll {r([1,9]):.2f} (peaks {np.percentile(abs(E[:,[1,9]]),99):.1f}, outward {(E[:,1]-E[:,9]).mean()/2:+.2f}), pitch joints {r([2,3,5,10,11,13]):.2f}")
F=np.zeros((n,2)); R=np.zeros((n,2))
for i in range(max(0,s-200),min(n,e+1)):
  dd.qpos[:3]=P[i]; dd.qpos[3:7]=Q[i]*(1,-1,-1,-1); dd.qpos[adr]=q[i]; mujoco.mj_kinematics(m,dd); F[i]=dd.xpos[ft,0]; R[i]=[np.degrees(np.arcsin(np.clip(-dd.xmat[k].reshape(3,3)[2,0],-1,1))) for k in ft]
on=np.stack([d["LeftFootForceSensor_fz"],d["RightFootForceSensor_fz"]],1)>60; v=np.convolve(np.gradient(P[:,0],.005),np.ones(20)/20,"same"); L=[]
for k in(0,1):
  for i in np.where(on[1:,k]&~on[:-1,k])[0]+1:
    if i>s+100 and i<e-5 and not on[i-30:i,k].any(): L.append((i,F[i,k]-P[i,0]-v[i]/np.sqrt(9.81/.75),R[i,k]))
L=np.array(sorted(L))
if len(L): print(f"FEET {sys.argv[2]} {len(L)} landings, foot against the capture point {100*np.median(L[:,1]):+.1f} cm (worst tenth {100*np.percentile(L[:,1],10):+.1f}), sole pitch {np.median(L[:,2]):+.1f} deg | {'fell %.1f s after arming'%((e-s)*.005) if fall else 'no fall'}")
