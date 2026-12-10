"""gru_probe_plot.py <out_dir> <gru_probe_*.json>...: figures of the GRU terrain-height probe (gru_probe.py).

Per student: erreur vs N (images où la cellule a été vue) with the fitted sigma_N = sqrt(sigma1^2 / N + sigma0^2),
erreur vs pas depuis la remise à zéro de h, and calibration vs N. Prints the numbers as a markdown table.
"""

import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
COL = ["#7f7f7f", "#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
MIN_N = 200  # samples per bin to plot it


def series(r, pre, zi, what):
  n = r[f"{pre}_n"][zi]
  if what == "rms":
    v = [math.sqrt(s / c) * 100 if c >= MIN_N else None for s, c in zip(r[f"{pre}_sq"][zi], n)]
  elif what == "mae":
    v = [s / c * 100 if c >= MIN_N else None for s, c in zip(r[f"{pre}_abs"][zi], n)]
  elif what == "cal":
    v = [s / c if c >= MIN_N else None for s, c in zip(r[f"{pre}_cal"][zi], n)]
  else:
    v = [s / c * 100 if c >= MIN_N else None for s, c in zip(r[f"{pre}_sig"][zi], n)]
  return v


for path in sys.argv[2:]:
  r = json.load(open(path))
  lab = r["label"]
  zones, nmax = r["zones"], r["nmax"]
  ns = list(range(nmax))

  fig, axes = plt.subplots(1, 2, figsize=(13, 5))
  for zi, zn in enumerate(zones):
    rms = series(r, "n", zi, "rms")
    xs = [n for n in ns if rms[n] is not None]
    ys = [rms[n] for n in xs]
    if not xs:
      continue
    axes[0].plot(xs, ys, "o-", ms=3, color=COL[zi], label=zn)
    f = r["fits"][zn]
    if zi >= 1 and not math.isnan(f["sigma0_cm"]) and not math.isnan(f["sigma1_cm"]):
      th = [math.sqrt(f["sigma1_cm"] ** 2 / n + f["sigma0_cm"] ** 2) for n in range(1, nmax)]
      axes[1].plot(xs, ys, "o", ms=3, color=COL[zi], label=f"{zn} (réseau)")
      axes[1].plot(range(1, nmax), th, "-", color=COL[zi], alpha=0.7,
                   label=f"théorie σ1 {f['sigma1_cm']:.1f}, σ0 {f['sigma0_cm']:.1f} cm")
  axes[0].set(xlabel="N : images depuis la remise à zéro où la cellule a été vue", ylabel="erreur RMS [cm]",
              title=f"{lab} : erreur de hauteur vs N")
  axes[1].set(xlabel="N", ylabel="erreur RMS [cm]", title="réseau vs σ_N = sqrt(σ1²/N + σ0²)")
  for a in axes:
    a.grid(alpha=0.3)
    a.set_ylim(bottom=0)
  axes[0].legend(fontsize=8)
  axes[1].legend(fontsize=7)
  fig.tight_layout()
  fig.savefig(os.path.join(out, f"{lab}_erreur_vs_N.png"), dpi=130)
  plt.close(fig)

  ke = r["k_edges"]
  fig, ax = plt.subplots(figsize=(7, 5))
  for zi, zn in enumerate(zones):
    rms = series(r, "k", zi, "rms")
    xs = [ke[i] * 0.02 for i in range(len(ke)) if rms[i] is not None]
    ys = [v for v in rms if v is not None]
    ax.plot([max(x, 0.01) for x in xs], ys, "o-", ms=3, color=COL[zi], label=zn)
  ax.set_xscale("log")
  ax.set(xlabel="temps depuis la remise à zéro de h [s] (début du bin)", ylabel="erreur RMS [cm]",
         title=f"{lab} : erreur vs historique du GRU")
  ax.grid(alpha=0.3, which="both")
  ax.set_ylim(bottom=0)
  ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(os.path.join(out, f"{lab}_erreur_vs_historique.png"), dpi=130)
  plt.close(fig)

  fig, ax = plt.subplots(figsize=(7, 5))
  for zi, zn in enumerate(zones):
    cal = series(r, "n", zi, "cal")
    xs = [n for n in ns if cal[n] is not None]
    ax.plot(xs, [cal[n] for n in xs], "o-", ms=3, color=COL[zi], label=zn)
  ax.axhline(0.683, color="k", ls="--", lw=1, label="68 % (gaussienne calibrée)")
  ax.set(xlabel="N", ylabel="fraction |err| < σ", title=f"{lab} : calibration de σ prédit", ylim=(0, 1))
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(os.path.join(out, f"{lab}_calibration.png"), dpi=130)
  plt.close(fig)

  print(f"\n### {lab} ({r['envs']} envs, {r['eval_steps']} pas d'évaluation, chutes {r['falls']})\n")
  print("| zone | RMS N=0 | N=1 | N=3 | N=10 | N>=20 | σ1 | σ0 | calibration | RMS k<0.1 s | k 1-2 s | k>=4 s |")
  print("|---|---|---|---|---|---|---|---|---|---|---|---|")
  for zi, zn in enumerate(zones):
    nn = r["n_n"][zi]

    def rms_range(lo, hi, pre="n", cnt=None):
      cnt = cnt or r[f"{pre}_n"][zi]
      s = sum(r[f"{pre}_sq"][zi][lo:hi])
      c = sum(cnt[lo:hi])
      return f"{100 * math.sqrt(s / c):.1f}" if c >= MIN_N else "-"

    k1 = [i for i, e in enumerate(ke) if e * 0.02 < 0.1]
    k2 = [i for i, e in enumerate(ke) if 1 <= e * 0.02 < 2]
    k3 = [i for i, e in enumerate(ke) if e * 0.02 >= 4]
    cal = sum(r["n_cal"][zi]) / max(sum(nn), 1)
    f = r["fits"][zn]
    print(f"| {zn} | {rms_range(0, 1)} | {rms_range(1, 2)} | {rms_range(3, 4)} | {rms_range(10, 11)} | "
          f"{rms_range(20, nmax)} | {f['sigma1_cm']:.1f} | {f['sigma0_cm']:.1f} | {cal:.2f} | "
          f"{rms_range(k1[0], k1[-1] + 1, 'k')} | {rms_range(k2[0], k2[-1] + 1, 'k') if k2 else '-'} | "
          f"{rms_range(k3[0], k3[-1] + 1, 'k') if k3 else '-'} |")
