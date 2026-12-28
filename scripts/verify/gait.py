"""gait.py <log.bin> <label>: how the robot walks forward. Speed and steps; how far the body goes over the carrying foot; where and how the foot lands; what the ankle does at the push-off; how soft it is.
mc_mujoco or robot log. Only the seconds with a forward command and nothing else count, after 1.5 s of it. The foot is a flat 23.5 cm plate, its ankle 10 cm above."""
import sys, os, numpy as np
src = open("scripts/stairs/walk_metrics.py").read()
src = src.replace('"NewRLQPController_RL_currentObservation_5")', '"NewRLQPController_RL_currentObservation_5", "NewRLQPController_joint_torque_Nm_")')
exec(compile(src[:src.index("\ndef bands(")], "wm", "exec"))
ARMS = [f"{s}_{j}" for s in "LR" for j in ("SHOULDER_P", "SHOULDER_R", "SHOULDER_Y", "ELBOW_P", "ELBOW_Y", "WRIST_R", "WRIST_Y")]
qa = [m.jnt_qposadr[i] if (i := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, a)) >= 0 else -1 for a in ARMS]
com = np.zeros((n, 3))
for i in range(n):
  dd.qpos[:3] = pos[i]; dd.qpos[3:7] = qw[i]
  for k, a in enumerate(adr): dd.qpos[a] = q[i, k]
  for k, a in enumerate(qa):
    if a >= 0 and f"qIn_{16 + k}" in z: dd.qpos[a] = z[f"qIn_{16 + k}"][i]
  mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd); com[i] = dd.subtree_com[1]
s_ = lambda x, h: np.convolve(np.pad(x, (h, h), "edge"), np.ones(2 * h + 1) / (2 * h + 1), "valid")
h = np.stack([s_(R[:, k, 0], int(.6 * fs)) for k in (0, 1)], 1); h /= np.linalg.norm(h, axis=1)[:, None]; lat = np.stack([-h[:, 1], h[:, 0]], 1)  # heading, averaged over about one step
pt = lambda x: np.stack([fp[:, j] + fR[:, j] @ np.array([x, 0, -.10]) for j in (0, 1)], 1); toe, heel, mid = pt(.1325), pt(-.1025), pt(.015)
pitch = np.degrees(np.arcsin(np.clip(-fR[:, :, 2, 0], -1, 1))); pitch -= np.median(pitch[rest], 0) if rest.any() else pitch[pre].mean(0)  # > 0: toe down
v = np.stack([s_(np.gradient(com[:, k], dt), int(.03 * fs)) for k in range(3)], 1); vf = (v[:, :2] * h).sum(1)
tq = np.stack([z[f"NewRLQPController_joint_torque_Nm_{i}"] for i in (5, 13, 3, 11)], 1) if "NewRLQPController_joint_torque_Nm_5" in z else np.full((n, 4), np.nan)
wa = np.stack([s_(np.gradient(q[:, i], dt), int(.02 * fs)) for i in (5, 13)], 1)
fwd = ok & (vc[:, 0] > .05) & (np.abs(vc[:, 1]) < .04) & (np.abs(vc[:, 2]) < .06); last = np.cumsum(fwd) - np.maximum.accumulate(np.where(~fwd, np.cumsum(fwd), 0)); fwd &= last > 1.5 * fs
M = {k: [] for k in ("len", "time", "ds", "over", "ahead", "back", "heel", "toe", "tdown", "land_p", "knee", "roll_off", "ank_t", "ank_w", "v_lo", "v_hi", "shift", "half", "fz", "vz")}
for j in (0, 1):
  on = F[:, j] > 40; up = np.where(~on[1:] & on[:-1])[0] + 1; dn = np.where(on[1:] & ~on[:-1])[0] + 1; o = 1 - j
  for a in up:
    b = dn[dn > a]
    if not len(b) or b[0] - a < .15 * fs or not fwd[a:b[0]].all(): continue
    b = b[0]; f = h[b]; M["time"].append((b - a) / fs); M["len"].append(100 * (fp[b, j, :2] - fp[b, o, :2]) @ f)  # step: ahead of the other foot
    M["over"].append(100 * (com[b, :2] - mid[b, o, :2]) @ f); M["ahead"].append(100 * (mid[b, j, :2] - com[b, :2]) @ f)  # body past the middle of the carrying foot; landing foot past the body
    x = (fp[a:b, j, :2] - fp[a, j, :2]) @ f; k = a + np.argmax(fp[a:b, j, 2]); M["back"].append(100 * ((com[a:b, :2] - mid[a:b, j, :2]) @ f).max())  # how far behind the body the foot hangs
    M["heel"].append(100 * (heel[a:b, j, 2].max() - heel[a, j, 2])); M["toe"].append(100 * (toe[a:b, j, 2].max() - toe[a, j, 2])); M["tdown"].append(pitch[a:b, j].max()); M["land_p"].append(pitch[b, j]); M["knee"].append(np.degrees(q[a:b, 3 if j == 0 else 11].max()))
    c = dn[dn < a]
    if len(c) and a - c[-1] < 4 * fs:
      e = slice(max(c[-1], a - int(.35 * fs)), a); w_ = np.nanmax(np.abs(tq[e, j])); M["ank_t"].append(w_); p = tq[e, j] * wa[e, j]; M["ank_w"].append(np.nansum(np.clip(p, 0, None)) * dt); ld = np.where(F[e, j] > .15 * BW)[0]; M["roll_off"].append(pitch[e, j][ld].max() if len(ld) else np.nan)  # heel up while still loaded
    e = slice(a, b); M["v_lo"].append(vf[e].min()); M["v_hi"].append(vf[e].max()); M["shift"].append(100 * abs((com[e, :2] - mid[e, o, :2]) @ lat[b]).min())  # sideways, how close to the carrying foot the body comes
    g = b + np.argmax(F[b:b + int(1.2 * fs), j] > F[b:b + int(1.2 * fs), o]); M["half"].append((g - b) / fs); M["fz"].append(F[b:b + int(.15 * fs), j].max() / BW); r = max(a, b - int(.02 * fs)); M["vz"].append(-(fp[b, j, 2] - fp[r, j, 2]) / (dt * (b - r)))
A = lambda k: np.nanmean(M[k]) if M[k] else np.nan
D = fwd & (F > 40).all(1); acc = np.gradient(v[:, 2], dt)
print(f"GAIT2 {lab} | {len(M['len'])} steps, asked {np.median(vc[fwd, 0]) if fwd.any() else 0:.2f} m/s, speed {vf[fwd].mean():.3f} (inside a step {A('v_lo'):+.2f} to {A('v_hi'):+.2f}) | step {A('len'):.1f} cm, foot in the air {A('time'):.2f} s, both feet down {100 * D.sum() / max(1, fwd.sum()):.0f} % "
      f"| body past the carrying foot when the other lands {A('over'):+.1f} cm, landing foot past the body {A('ahead'):+.1f} cm | in the air: foot up to {A('back'):.1f} cm behind the body, heel up {A('heel'):.1f} toe up {A('toe'):.1f} cm, toe down {A('tdown'):.0f} deg, knee {A('knee'):.0f} deg "
      f"| lands toe down {A('land_p'):+.1f} deg | sideways, body {A('shift'):.1f} cm from the carrying foot at best, half of the weight after {A('half'):.2f} s | before leaving: ankle torque {A('ank_t'):.0f} N.m, work {A('ank_w'):.1f} J, heel up while loaded {A('roll_off'):.1f} deg "
      f"| landing {A('vz'):.2f} m/s, {A('fz'):.2f} of the weight | vertical acceleration {acc[fwd].std():.2f} m/s2, weight {BW:.0f} N")
