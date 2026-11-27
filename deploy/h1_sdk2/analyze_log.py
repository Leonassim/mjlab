"""Summarize and plot an H1 deployment log (h1_deploy.py).

  python analyze_log.py logs/h1_YYYYmmdd_HHMMSS.npz [--out report_dir]
  python analyze_log.py logs/h1_YYYYmmdd_HHMMSS.parts   # after a crash

Writes a text summary (states, loop timing, tracking, torques, IMU) and plots:
joint targets vs positions, torques, gravity and gyro, commands and states.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PEAK = {"hip": 200.0, "torso": 200.0, "knee": 300.0, "ankle": 40.0,
        "shoulder_pitch": 40.0, "shoulder_roll": 40.0, "shoulder_yaw": 18.0,
        "elbow": 18.0}  # fmt: skip


def peak_of(name: str) -> float:
  for k, v in PEAK.items():
    if k in name and not (k == "hip" and "shoulder" in name):
      return v
  return np.inf


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("log")
  p.add_argument("--out")
  a = p.parse_args()
  if Path(a.log).is_dir():  # parts of a run that did not stop cleanly
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from h1_deploy import merge_parts

    merged = Path(a.log).with_suffix(".npz")
    merge_parts(Path(a.log), merged)
    print(f"merged {a.log} -> {merged}")
    a.log = str(merged)
  L = np.load(a.log, allow_pickle=True)
  out = Path(a.out or Path(a.log).with_suffix(""))
  out.mkdir(parents=True, exist_ok=True)
  names = list(L["joint_names"])
  t, state = L["t"], L["state"]
  q, target, tau = L["q"], L["target"], L["tau_est"]
  lines = [
    f"log {a.log}",
    f"policy {L['policy_path']} sha256 {str(L['policy_sha256'])[:12]}",
  ]
  if "stand_path" in L and str(L["stand_path"]):
    lines.append(f"stand  {L['stand_path']} sha256 {str(L['stand_sha256'])[:12]}")
  lines.append(f"duration {t[-1]:.1f} s, {len(t)} ticks")
  dt = np.diff(t)
  lines.append(
    f"loop period mean {1000 * dt.mean():.2f} ms, p99 {1000 * np.percentile(dt, 99):.2f} ms, "
    f"max {1000 * dt.max():.1f} ms; robot state age max {1000 * L['state_age'].max():.1f} ms"
  )
  for ev in L["events"]:
    lines.append(f"  t {float(ev[0]):7.2f} s  -> {ev[1]} {ev[2]}")
  walk = state == "WALK"
  for label in ("RAMP", "STAND", "WALK"):
    mask = state == label
    if not mask.any():
      continue
    err = np.degrees(np.abs(target[mask] - q[mask]))
    ratio = np.abs(tau[mask]) / np.array([peak_of(n) for n in names])
    lines.append(f"{label}: {mask.sum() * 0.002:.1f} s")
    for i in np.argsort(-ratio.max(0))[:5]:
      lines.append(
        f"  {names[i]:28s} |tau| max {np.abs(tau[mask][:, i]).max():6.1f} N*m "
        f"({100 * ratio[:, i].max():3.0f}% peak)  tracking err RMS {np.sqrt((err[:, i] ** 2).mean()):5.1f} deg"
      )
  g = L["gravity"]
  tilt = np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1)))
  lines.append(
    f"tilt max {tilt.max():.1f} deg (WALK {tilt[walk].max() if walk.any() else 0:.1f})"
  )
  if "action" in L:
    act = L["action"]
    lines.append(
      f"actions |a| max {np.abs(act).max():.2f}, mean change/step {np.abs(np.diff(act, axis=0)).mean():.3f}"
    )
  (out / "summary.txt").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))

  legs = [
    i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))
  ]
  fig, axs = plt.subplots(len(legs), 1, figsize=(11, 1.6 * len(legs)), sharex=True)
  for ax, i in zip(axs, legs, strict=True):
    ax.plot(t, q[:, i], lw=0.8, label="q")
    ax.plot(t, target[:, i], lw=0.8, label="target")
    ax.set_ylabel(names[i].replace("_joint", ""), fontsize=7)
  axs[0].legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(out / "legs_q_target.png", dpi=110)
  plt.close(fig)

  fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
  for i in legs:
    axs[0].plot(t, tau[:, i], lw=0.6, label=names[i].replace("_joint", ""))
  axs[0].set_ylabel("tau est [N*m]")
  axs[0].legend(fontsize=6, ncol=5)
  axs[1].plot(t, g, lw=0.8)
  axs[1].set_ylabel("gravity (IMU)")
  axs[2].plot(t, L["gyro"], lw=0.6)
  axs[2].set_ylabel("gyro [rad/s]")
  axs[3].plot(t, L["cmd"], lw=0.8)
  states = sorted(set(state))
  axs[3].plot(t, [states.index(s) * 0.2 - 0.6 for s in state], "k", lw=1)
  axs[3].set_ylabel(f"cmd; state ({', '.join(states)})", fontsize=7)
  axs[3].set_xlabel("t [s]")
  fig.tight_layout()
  fig.savefig(out / "torques_imu_cmd.png", dpi=110)
  plt.close(fig)
  print(f"report in {out}")


if __name__ == "__main__":
  main()
