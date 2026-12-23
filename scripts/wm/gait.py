"""gait.py <run> <ckpt> <label>: a whole walk (3 s still, 9 s forward, 4 s still) of one policy in the training simulator, measured with the code
that measures the robot's logs (real_metrics.py), sensors only, 200 Hz. The physics step comes from RHPS1_PHYS_DT. Through probe.sh.
gait.py real <log.bin> <t0> <t1> [<t0> <t1>...]: the same line for the robot, forward walks only."""
import contextlib,io,os,sys,numpy as np
S=os.path.dirname(os.path.abspath(__file__))+'/../stairs/'; SRC=open(S+'real_metrics.py').read(); HEAD,TAIL=SRC.split('# mc_log_ui only lives')[0],SRC[SRC.index('t = np.array(log["t"], float)'):]
C='NewRLQPController_'
def measure(log,argv):
  """real_metrics.py on a log dictionary, plus step rate, joint strokes, posture and lag."""
  sys.argv=argv; N={'__name__':'m'}; exec(HEAD,N); N['log']=log
  with contextlib.redirect_stdout(io.StringIO()): exec(TAIL,N)
  q,qt,w,dt,walk,G=(N[k] for k in ('q','qt','w','dt','walk','G')); T=sum(b-a for a,b in walk)*dt
  if not walk: return None
  W=np.concatenate([np.arange(a+int(1/dt),b) for a,b in walk]); d=np.degrees; st=lambda k:d(np.percentile(q[W][:,k],97)-np.percentile(q[W][:,k],3)); L=N['LEG']
  e=[np.sqrt(np.mean((qt[W-k][:,L]-q[W][:,L])**2)) for k in range(0,40)]
  return dict(enc26=N['band'](d(np.gradient(q[:,L],dt,axis=0))),corps26=N['band'](w),pose=np.median(N['V']) if N['V'] else np.nan,pic=np.median(N['K']) if N['K'] else np.nan,leve=np.median(N['L']) if N['L'] else np.nan,
    pas_s=len(N['V'])/T,genou=(st(3)+st(11))/2,hanche=(st(2)+st(10))/2,cheville=(st(5)+st(13))/2,roulis=d(np.std(N['ro'][W])),tangage=d(np.std(N['pi'][W])),retard=1e3*dt*int(np.argmin(e)),suivi=d(min(e)))
if __name__=='__main__' and sys.argv[1]=='real':
  import subprocess,tempfile
  p,ts=sys.argv[2],[float(x) for x in sys.argv[3:]]; src=SRC[SRC.index('  subprocess.run('):SRC.index('t = np.array(log["t"], float)')]
  with tempfile.TemporaryDirectory() as tmp: sys.argv=['x',p]; exec(src.replace('\n  log =','\nlog =').lstrip(),globals())
  R=[measure(log,['x','r',str(a),str(b)]) for a,b in zip(ts[::2],ts[1::2])]; R=[r for r in R if r]; print('GAIT robot',len(R),' '.join(f"{k} {np.mean([r[k] for r in R]):.3f}" for k in R[0])); sys.exit()
if __name__=='__main__':
  import torch,mjlab.tasks.tracking.config.rhps1.stairs as SS
  argv=list(sys.argv); src=open(S+'fielddiag.py').read(); a,b=src.split('env = RslRlVecEnvWrapper('); ns={'__name__':'f'}; exec(a,ns); cfg=ns['cfg']
  T0,T1,T2=3.,12.,16.
  def cmd(env,command_name):
    t=env.episode_length_buf*env.step_dt; o=torch.zeros(env.num_envs,3); o[:,0]=((t>=T0)&(t<T1)).float(); return o
  import mjlab.tasks.tracking.config.rhps1.env_cfgs as E; E._reference_velocity_command=cmd  # the policy's command filter reads it at run time
  exec('env = RslRlVecEnvWrapper('+b.split('tm = u.termination_manager')[0].split('from mjlab.tasks.tracking.config.rhps1.stairs')[0],ns)
  u,pol,env,obs=ns['u'],ns['pol'],ns['env'],ns['obs']; r=u.scene['robot']; n=u.num_envs; J=["L_CROTCH_Y","L_CROTCH_R","L_CROTCH_P","L_KNEE_P","L_ANKLE_R","L_ANKLE_P","CHEST_Y","CHEST_P","R_CROTCH_Y","R_CROTCH_R","R_CROTCH_P","R_KNEE_P","R_ANKLE_R","R_ANKLE_P","HEAD_Y","HEAD_P"]
  ji=[r.joint_names.index(j) for j in J]; h=u.physics_dt; sub=max(1,int(round(.005/h))); rec={k:[] for k in 'q qt w g f'.split()}; acc=[]; term=u.action_manager.get_term('joint_pos'); sens=u.scene['stairs_feet']; up0=u.scene.update
  def upd(dt):
    up0(dt=dt); acc.append(sens.data.force.reshape(n,2,-1,3).sum(2)[...,2].abs().clone())
    if len(acc)==sub:
      rec['f'].append(torch.stack(acc).mean(0)); acc.clear(); d=getattr(r,'_rhps1_deflection',0.); rec['q'].append((r.data.joint_pos+d)[:,ji].clone()); rec['qt'].append(r.data.joint_pos_target[:,ji].clone())
      rec['w'].append(r.data.root_link_ang_vel_b.clone()); rec['g'].append(r.data.projected_gravity_b.clone())
  u.scene.update=upd; fell=torch.zeros(n,dtype=torch.bool)
  for i in range(int(T2/u.step_dt)):
    with torch.no_grad(): obs,_,done,_=env.step(pol(obs))
    fell|=done.bool()&u.termination_manager.terminated
  X={k:torch.stack(v,1).numpy() for k,v in rec.items()}; M=X['q'].shape[1]; t=np.arange(M)*.005; c=np.zeros((M,3)); c[(t>=T0)&(t<T1),0]=.3; R=[]
  for e in range(n):
    if fell[e]: continue
    log={'t':t}|{f'qIn_{i}':X['q'][e,:,i] for i in range(16)}|{f'{C}RL_q_{i}':X['qt'][e,:,i] for i in range(16)}|{f'{C}RL_currentObservation_{15+i}':X['w'][e,:,i] for i in range(3)}|{f'{C}RL_currentObservation_{18+i}':X['g'][e,:,i] for i in range(3)}
    log|={f'{C}velCmd_{a}':c[:,i] for i,a in enumerate('xyz')}|{f'{C}RL_currentAction_{i}':np.ones(M) for i in range(30)}|{'LeftFootForceSensor_fz':X['f'][e,:,0],'RightFootForceSensor_fz':X['f'][e,:,1]}; m=measure(log,['x','sim','sim'])
    if m: R.append(m)
  Q=lambda k,p:np.nanpercentile([r[k] for r in R],p); print(f"GAIT {argv[3]} {len(R)} robots, chutes {int(fell.sum())}/{n} "+' '.join(f"{k} {np.nanmean([r[k] for r in R]):.3f} [{Q(k,10):.3f},{Q(k,90):.3f}]" for k in R[0]))
