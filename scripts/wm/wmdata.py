"""wmdata.py: real windows (filtered states, debiased foot wrenches, initial spring deflections)."""
import glob,os,numpy as np,mujoco
from scipy.signal import savgol_filter
D=os.path.expanduser('~/mjlab-rhps1/logs/wm/data/')
MC=["L_CROTCH_Y","L_CROTCH_R","L_CROTCH_P","L_KNEE_P","L_ANKLE_R","L_ANKLE_P","CHEST_Y","CHEST_P","R_CROTCH_Y","R_CROTCH_R","R_CROTCH_P","R_KNEE_P","R_ANKLE_R","R_ANKLE_P","HEAD_Y","HEAD_P",
 "L_SHOULDER_P","L_SHOULDER_R","L_SHOULDER_Y","L_ELBOW_P","L_ELBOW_Y","L_WRIST_R","L_WRIST_Y","L_HAND","R_SHOULDER_P","R_SHOULDER_R","R_SHOULDER_Y","R_ELBOW_P","R_ELBOW_Y","R_WRIST_R","R_WRIST_Y"]
TEST=("2026-12-18","2026-12-11-20")  # never used to fit anything
FS=200.
def load(jn):
  col=[MC.index(j) for j in jn]; out={}
  for f in sorted(glob.glob(D+'*.npz')):
    z=np.load(f); n=os.path.basename(f)[:-4]; q=z['qIn'][:,col].astype(float); sg=lambda x,k:savgol_filter(x,9,3,deriv=k,delta=1/FS,axis=0)
    armed=np.abs(z['act']).sum(1)>0; mv=armed&(np.abs(z['cmd']).sum(1)>0)
    F={}
    for s,o in (('L','R'),('R','L')):  # bias: what the sensor reads in the air (lowest decile of the raw Fz while walking)
      w=z['f'+s].astype(float); i=np.where(mv)[0]; lo=i[w[i,5]<np.percentile(w[i,5],10)]; F[s]=w-np.median(w[lo],0)
    out[n]=dict(t=z['t'],q=q,qd=sg(q,1),qdd=sg(q,2),ref=z['qOut'][:,col].astype(float),gyr=z['gyr'].astype(float),acc=savgol_filter(z['acc'],9,3,axis=0).astype(float),
      quat=z['wq'].astype(float),fL=F['L'],fR=F['R'],armed=armed,mv=mv,test=n.startswith(TEST))
  return out
def R_of(q):  # mc_rtc logs world->body: transpose of the body orientation
  M=np.zeros(9); mujoco.mju_quat2Mat(M,q/np.linalg.norm(q)); return M.reshape(3,3).T
class Inv:
  """Joint torques the links needed (inverse dynamics with the measured wrenches), and the base force left unexplained."""
  def __init__(s,m,jn):
    s.m,s.d=m,mujoco.MjData(m); p=lambda n:next(m.joint(i).id for i in range(m.njnt) if m.joint(i).name.endswith(n))
    s.qa=np.array([m.jnt_qposadr[p(j)] for j in jn]); s.va=np.array([m.jnt_dofadr[p(j)] for j in jn])
    b=lambda n:next(i for i in range(m.nbody) if m.body(i).name.endswith(n)); s.f={'L':b('L_ANKLE_P_LINK'),'R':b('R_ANKLE_P_LINK')}
    s.mass=m.body_mass.sum()
  def __call__(s,L,i):
    m,d=s.m,s.d; R=R_of(L['quat'][i]); d.qpos[:3]=0,0,5.; mujoco.mju_mat2Quat(d.qpos[3:7],R.ravel()); d.qpos[s.qa]=L['q'][i]
    d.qvel[:]=0; d.qvel[3:6]=L['gyr'][i]; d.qvel[s.va]=L['qd'][i]; d.qacc[:]=0; d.qacc[:3]=R@L['acc'][i]-[0,0,9.81]; d.qacc[s.va]=L['qdd'][i]*0
    mujoco.mj_inverse(m,d); tau=d.qfrc_inverse.copy()
    for k,b in s.f.items():
      Rf=d.xmat[b].reshape(3,3); w=L['f'+k][i]; p=d.xpos[b]+Rf@[0,0,-0.097]; J=np.zeros((3,m.nv)); Jr=np.zeros((3,m.nv)); mujoco.mj_jac(m,d,J,Jr,p,b)
      tau-=J.T@(Rf@w[3:])+Jr.T@(Rf@w[:3])
    return tau[s.va],tau[:6],R
