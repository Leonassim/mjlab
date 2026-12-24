"""on_robot.py: the memory network of fit.py, learnt in simulation only, read on the robot's real logs (real.py).
Speed: against the support foot's kinematics (foot taken as fixed on the ground, support = the lower foot, no force sensor), next to Waiko.
Falls: when its alarm rings against what happened (pelvis tilt), and how often it rings for nothing."""
import glob, os
import mujoco, numpy as np, torch, torch.nn as nn
from scipy.signal import savgol_filter
from mjlab.asset_zoo.robots.RHPS1.rhps1_constants import get_rhps1_robot_cfg
LEGS = [f"{s}_{j}" for s in "LR" for j in ("CROTCH_Y", "CROTCH_R", "CROTCH_P", "KNEE_P", "ANKLE_R", "ANKLE_P")]
m = get_rhps1_robot_cfg().spec_fn().compile(); d = mujoco.MjData(m)
qa = [m.joint(j).qposadr[0] for j in LEGS]; fb = [next(i for i in range(m.nbody) if m.body(i).name.endswith(f"{s}_ANKLE_P_LINK")) for s in "LR"]
ck = torch.load("logs/wm/latent/memory.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
KIND = os.environ.get("KIND", "ten instants"); W, TH = ck["nets"][KIND]; W = {k: v.numpy() for k, v in W.items()}; TH = 1.0 if TH is None else TH
elu = lambda v: np.where(v > 0, v, np.exp(np.minimum(v, 0)) - 1)
def net(I):  # (T, 30) normalised inputs -> (T, 6)
  if KIND == "memory":
    g = nn.GRU(128, 128, batch_first=True); g.load_state_dict({k[4:]: torch.tensor(v) for k, v in W.items() if k.startswith("mid.")})
    with torch.no_grad(): z = g(torch.tensor(elu(I @ W["inp.0.weight"].T + W["inp.0.bias"]), dtype=torch.float32)[None])[0][0].numpy()
  else:
    if KIND == "ten instants": p = np.concatenate([np.repeat(I[:1], 9, 0), I]); I = np.concatenate([p[9 - k:len(p) - k] for k in range(10)], 1)
    z = elu(elu(I @ W["inp.0.weight"].T + W["inp.0.bias"]) @ W["mid.0.weight"].T + W["mid.0.bias"])
  return z @ W["out.weight"].T + W["out.bias"]

def feet(q, g):  # sole centres and lowest corners in the heading frame, from the encoders and the tilt
  z = -g / np.linalg.norm(g); y = np.cross(z, [1., 0, 0]); y /= np.linalg.norm(y); R = np.stack([np.cross(y, z), y, z])  # body -> heading
  d.qpos[:] = 0; mujoco.mju_mat2Quat(d.qpos[3:7], R.ravel()); d.qpos[qa] = q; mujoco.mj_kinematics(m, d); o = []
  for b in fb:
    A = d.xmat[b].reshape(3, 3); o.append(np.r_[d.xpos[b] + A @ [.015, 0, -.1], min((d.xpos[b] + A @ [x, v, -.1])[2] for x in (.13, -.1) for v in (-.05, .05))])
  return o
tot = [0.0, 0.0]; rows = []
for f in sorted(glob.glob("logs/wm/latent_real/*.npz")):
  z = np.load(f); x, q, arm, t = z["x"], z["q"], z["armed"].copy(), z["t"]; n = len(t)
  if arm.sum() < 200: continue
  a, b = np.where(arm)[0][[0, -1]]; s = slice(a, b + 1)
  I = np.concatenate([x[s, 15:21], q[s], x[s, 69:81]], -1); P = net(np.clip((I - mu.numpy()) / sd.numpy(), -8, 8))
  risk = 1 / (1 + np.exp(-P[:, 5])); r3 = np.minimum(risk, np.minimum(np.roll(risk, 1), np.roll(risk, 2)))
  g = x[s, 18:21]; g = np.where(np.linalg.norm(g, axis=1, keepdims=True) > .1, g, np.array([0., 0, -1])); tilt = np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1), -1, 1))); T = t[s]
  mv = np.abs(z["cmd"][s]).sum(1) > .01
  K = np.array([feet(q[a + i], g[i]) for i in range(len(T))]); vk = -savgol_filter(K[:, :, :3], 5, 2, deriv=1, delta=.02, axis=0); wz = x[s, 17]
  vk[..., 0] += wz[:, None] * K[..., 1]; vk[..., 1] -= wz[:, None] * K[..., 0]
  up = K[:, 0, 3] - K[:, 1, 3]; one = np.abs(up) > .025; sup = (up > 0).astype(int); ref = vk[np.arange(len(T)), sup][:, :2]
  k = one & mv & (tilt < 12); e = lambda v: 100 * np.sqrt(((v[k] - ref[k]) ** 2).sum(1).mean()) if k.sum() > 50 else np.nan
  ev = np.where((tilt > 20) & (np.roll(tilt, 1) <= 20))[0]; al = np.where((r3 > TH) & (np.roll(r3, 1) <= TH))[0]
  falls = [i for j, i in enumerate(ev) if j == 0 or i - ev[j - 1] > 150]
  near = np.zeros(len(T), bool)
  for i in falls: near[max(0, i - 100):i + 250] = True
  false = [i for i in al if not near[i]]
  txt = []
  for i in falls:
    c = [j for j in al if i - 100 <= j <= i + 5]; txt.append(f"t {T[i]:.1f} s (tilt > 20 deg): " + (f"alarm {(i - c[0]) / 50:.2f} s before" if c else f"no alarm, risk max {risk[max(0, i - 100):i + 1].max():.2f}"))
  print(f"{os.path.basename(f)[:-4]} | moving {mv.sum() / 50:4.0f} s, armed {len(T) / 50:4.0f} s | speed against the support foot, cm/s: Waiko {e(x[s, 12:14]):5.1f}, network {e(P[:, :2]):5.1f} ({k.sum()} instants)"
        f" | alarms for nothing {len(false)} {[round(float(T[i]), 1) for i in false[:6]]} | {'; '.join(txt) or 'no large tilt, max %.1f deg' % tilt.max()}")
