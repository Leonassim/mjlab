"""lift_levers.py <walkbench KEEP_LOGS .bin> [label]: cost of a higher swing under the wkvlh reward, from a bench log: add D*sin^2 to each swing by leg IK (hip/knee/ankle
pitch, foot x and pitch kept), recompute fclear, pdrift, leg vibration and swing-knee pay per second of walking."""
import sys, math, os
src = open(os.path.expanduser("~/mjlab-rhps1/scripts/stairs/walk_metrics.py")).read()
exec(src[:src.index("def bands(mask)")])
D0 = {"CROTCH_Y": -.010533, "CROTCH_R": .028787, "CROTCH_P": -.271191, "KNEE_P": None, "ANKLE_R": None, "ANKLE_P": -.350679}
import re
txt = open(os.path.expanduser("~/mjlab-rhps1/src/mjlab/asset_zoo/robots/RHPS1/rhps1_constants.py")).read().splitlines()[815:835]
q0 = np.zeros(16)
for l in txt:
  g = re.search(r'"(\w+)": (-?[\d.]+)', l)
  if g and g[1] in ROBOT: q0[ROBOT.index(g[1])] = float(g[2])
k = max(1, round(0.005 / dt)); h_ = dt * k
Q = q[::k].copy(); P = pos[::k]; QW = qw[::k]; FF = F[::k]; MV = mv[::k]; N = len(Q)
leg = [[2, 3, 5], [10, 11, 13]]
def fk(i, qq, j):
  dd.qpos[:3] = P[i]; dd.qpos[3:7] = QW[i]
  for c, a in enumerate(adr): dd.qpos[a] = qq[c]
  mujoco.mj_kinematics(m, dd)
  b = feet[j]; M = dd.xmat[b].reshape(3, 3); f = R[i * k][:, 0]
  return np.array([dd.xpos[b] @ np.array([f[0], f[1], 0]), dd.xpos[b][2], math.asin(np.clip(-M[2, 0], -1, 1))])
sw = [segs((FF[:, j] < 10) & MV) for j in (0, 1)]
sw = [[(a, b) for a, b in s if (b - a) * h_ > 0.15] for s in sw]
FP = np.stack([fp[::k][:, j] for j in (0, 1)], 1)
def costs(Qn, FPn):
  v = np.gradient(FPn[..., :2], h_, axis=0); sp = np.linalg.norm(v, axis=-1)
  fc = pk = np.zeros(N); sk = np.zeros(N)
  for j in (0, 1):
    for a, b in sw[j]:
      g = min(FPn[max(a - 2, 0), j, 2], FPn[min(b + 2, N - 1), j, 2])
      hh = FPn[a:b, j, 2] - g
      fc = fc.copy(); fc[a:b] += (np.maximum(.08 - hh, 0) / .08) ** 2 * sp[a:b, j]
      kn = Qn[a:b, leg[j][1]] - Qn[a:b, leg[1 - j][1]]
      sk[a:b] += np.clip(kn / math.radians(20), 0, 1) * np.clip(sp[a:b, j] / .2, 0, 1)
  e = Qn[0].copy(); pdr = np.zeros((N, 12)); L = LEGS
  for i in range(N):
    e += h_ * (Qn[i] - e); pdr[i] = (np.maximum(np.abs(e - q0)[L] - .02, 0) / .05) ** 2
  vel = np.gradient(Qn[:, L], h_, axis=0)
  A = 1 / (1 + 2 * math.pi * 3 * h_); B = 1 - math.exp(-2 * math.pi * 10 * h_)
  x0 = h1 = h2 = y = np.zeros(12); lv = np.zeros(N)
  for i in range(N):
    h1n = A * (h1 + vel[i] - x0); h2 = A * (h2 + h1n - h1); h1 = h1n; x0 = vel[i]; y = y + B * (h2 - y); lv[i] = (y ** 2).sum()
  o = MV
  return np.array([-40 * fc[o].mean(), -2 * pdr[o].sum(1).mean(), -15 * lv[o].mean(), 8 * sk[o].mean()]), -2 * pdr[o].mean(0)
def lifted(D):
  Qn, Fn = Q.copy(), FP.copy()
  if D == 0: return Qn, Fn
  for j in (0, 1):
    for a, b in sw[j]:
      for i in range(a, b):
        d = D * math.sin(math.pi * (i - a) / (b - a)) ** 2
        x = Qn[i].copy(); tg = fk(i, x, j) + [0, d, 0]
        for _ in range(4):
          y0 = fk(i, x, j); J = np.zeros((3, 3))
          for c, jn in enumerate(leg[j]):
            z_ = x.copy(); z_[jn] += 1e-4; J[:, c] = (fk(i, z_, j) - y0) / 1e-4
          x[leg[j]] += np.linalg.solve(J, tg - y0)
        Qn[i] = x; Fn[i, j, 2] += d
  return Qn, Fn
dur = [(b - a) * h_ for s in sw for a, b in s]
print(f"== {lab}: {len(dur)} swings, median swing {np.median(dur):.2f} s, walking {MV.sum()*h_:.0f} s, swings/s {len(dur)/(MV.sum()*h_):.2f}")

def swh(FPn, H=.06):
  sp=np.linalg.norm(np.gradient(FPn[...,:2],h_,axis=0),axis=-1); r=np.zeros(N)
  for j in (0,1):
    for a,b in sw[j]:
      g=min(FPn[max(a-2,0),j,2],FPn[min(b+2,N-1),j,2]); r[a:b]+=np.clip((FPn[a:b,j,2]-g)/H,0,1)*np.clip(sp[a:b,j]/.2,0,1)
  return r[MV].mean()
rows=[]
for D in (0,.01,.02,.03,.04):
  Qn,Fn=lifted(D); c,_=costs(Qn,Fn); rows.append((c,swh(Fn)))
for name,f in {"now":lambda c,s:c.sum(),"FCLEAR -80":lambda c,s:c.sum()+c[0],"SWINGH 20":lambda c,s:c.sum()+20*s,"SWINGH 40":lambda c,s:c.sum()+40*s,"SWINGH 60":lambda c,s:c.sum()+60*s}.items():
  v=np.array([f(c,s) for c,s in rows]); print(f"  {name:11s} gain vs +0 cm:", " ".join(f"+{i}:{x:5.2f}" for i,x in enumerate(v-v[0])))
