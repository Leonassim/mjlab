"""relsum.py <label> <log>...: one line per mc_mujoco stairs run (tread 0.27) + a summary line.
RLQP_STAIRS_YAW_DEG / RLQP_STAIRS_GAP as given to mc_mujoco_stairs.sh: progress is measured along the stairs axis,
head = heading error to that axis when the pelvis reaches the first riser."""
import sys, os, numpy as np
from mc_log_ui import read_log
lab = sys.argv[1]; rows = []
logs = [f for f in sys.argv[2:] if os.path.isfile(f)]
skipped = len(sys.argv[2:]) - len(logs)
for f in logs:
    d = read_log(f); t = np.array(d['t'])
    psi = np.radians(float(os.environ.get('RLQP_STAIRS_YAW_DEG', 0))); gap = float(os.environ.get('RLQP_STAIRS_GAP', 0.30))
    py, pz = np.array(d['FloatingBase_position_y']), np.array(d['FloatingBase_position_z'])
    # axial coordinate, shifted so the first riser sits at 0.30 as in the default scene
    px = np.array(d['FloatingBase_position_x']) * np.cos(psi) + py * np.sin(psi) - gap + 0.30
    try:  # mc_rtc logs the inverse quaternion
        qw, qx, qy, qz = (np.array(d[f'FloatingBase_orientation_{k}']) for k in 'wxyz')
        yaw = -np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    except KeyError:
        yaw = None
    act = np.abs(np.array(d['NewRLQPController_RL_currentAction_0'])) > 0
    t0 = t[np.argmax(act)] if act.any() else 0.0
    fall = np.where(pz < 0.55)[0]; tf = t[fall[0]] if len(fall) else None
    end = fall[0] if len(fall) else len(t)
    xm = px[:end].max(); plat = xm > 1.04; down = xm > 3.5
    r = np.where(px[:end] > 0.25)[0]
    head = np.degrees(np.angle(np.exp(1j * (yaw[r[0]] - psi)))) if yaw is not None and len(r) else np.nan
    m = act.copy(); m[end:] = False
    kn = np.maximum(np.abs(np.array(d['torque_L_KNEE_P'])), np.abs(np.array(d['torque_R_KNEE_P'])))
    v = np.stack([np.array(d[f'NewRLQPController_RL_currentObservation_{i}']) for i in range(69, 81)], 1)
    rows.append((tf is None, plat, down, tf, xm, 100 * (kn[m] >= 105).mean(), np.abs(v[m]).max(), head))
    print(f"  {os.path.basename(f)[-23:-4]} fall {('%.1f' % (tf - t0)) + ' s after arm' if tf else 'none':18s} max x {xm:4.2f} platform {int(plat)} down {int(down)} head {head:+5.1f} deg | knee>=105 {rows[-1][5]:4.1f}% | leg vmax {rows[-1][6]:.1f} rad/s")
n = len(rows)
print(f"RELBENCH {lab}: {'SKIPPED ' + str(skipped) + ' runs, ' if skipped else ''}no-fall {sum(r[0] for r in rows)}/{n}, platform {sum(r[1] for r in rows)}/{n}, down {sum(r[2] for r in rows)}/{n} | knee>=105 {np.mean([r[5] for r in rows]):.1f}% | leg vmax {max(r[6] for r in rows):.1f} | |head| max {np.nanmax([abs(r[7]) for r in rows]) if any(np.isfinite(r[7]) for r in rows) else float('nan'):.1f} deg")
