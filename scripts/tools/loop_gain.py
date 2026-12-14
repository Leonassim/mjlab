"""loop_gain.py <name>=<policy.onnx>:<451|126> ...: how much the policy x robot loop amplifies a leg vibration, per frequency.

||(I - H G)^-1|| on the 12 leg joints (1 = nothing). G: target -> encoder response measured on the robot walking slots 18 and 28
(2026-12-14, rhps1c), and in mc_mujoco at 30 ms. H: policy Jacobian at 48 recorded robot states, joint positions and velocities in,
previous action fed back. Robot that day: slot 28 (6.2 at 3 Hz, 3.2 at 4 Hz) shook, slot 18 (2.5, 1.7) did not; mc_mujoco at 10 ms
gives the robot's numbers, at 30 ms it hides the shake. Linear and leg-only: balance, gyro and base velocity are not in it.
Not a verdict on its own: wkvma went from 7.3 to 3.2 at 3 Hz and walked no calmer in mc_mujoco (2026-12-14).
"""
import os, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
D = np.load(Path(__file__).parents[2] / "docs/data/loop_gain_2026-12-14.npz"); Gr, Gs, sc = D["G_robot"], D["G_sim30"], D["scale"]
dt, N, F = .005, 200, np.arange(2, 9); fil = lambda K, w: 1 / (1 + 1j * w / np.sqrt(K)) ** 2
def jac(path,n,own18=False):
  S=ort.InferenceSession(path,providers=['CPUExecutionProvider']); nm=S.get_inputs()[0].name; run=lambda o:S.run(None,{nm:o[None]})[0][0]; Js=[]
  for o in (D['x451'] if n==451 else D['x126']):
    J=np.zeros((30,90))
    for c,ix in enumerate(range(21,111)):
      e=.02 if ix<51 else(.1 if ix<81 else .05); p=o.copy();p[ix]+=e;q=o.copy();q[ix]-=e; J[:,c]=(run(p)-run(q))/(2*e)
    Js.append(J)
  return Js
def peak(Js,G,ex=lambda w:1.):
  r=[]
  for J in Js:
    v=[]
    for f0 in F:
      w=2*np.pi*f0; H=np.diag(sc)@np.linalg.inv(np.eye(30)-np.exp(-1j*w*dt)*J[:,60:])@(J[:,:30]+1j*w*J[:,30:60]); L=H[18:,18:]@np.diag(G[int(round(f0*N*dt))]*ex(w)); v.append(np.linalg.norm(np.linalg.inv(np.eye(12)-L),2))
    r.append(v)
  r=np.array(r); return np.median(r,0), np.median(r.max(1)), np.quantile(r.max(1),.9)
P=dict(a.split('=') for a in sys.argv[1:])
for k,v in P.items():
  path,n=v.rsplit(':',1); Js=jac(os.path.expanduser(path),int(n)); print('==',k,'Hz',F)
  def show(l,*a): m,p,q=peak(Js,*a); print(f"  {l:22s} {' '.join(f'{x:5.1f}' for x in m)} | pic {p:5.1f} p90 {q:5.1f}")
  show('robot mesure',Gr); show('simu 30 ms',Gs); show('simu 10 ms',Gs,lambda w:np.exp(1j*w*.02)); show('simu 0 ms',Gs,lambda w:np.exp(1j*w*.03))
  for K in(800,2500,4000): show(f'robot, raideur {K}',Gr,lambda w:fil(K,w)/fil(1600,w))
