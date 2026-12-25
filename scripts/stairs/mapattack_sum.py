"""mapattack_sum.py <label>: mean over the seeds of mapattack.py's results, one line per ground."""
import glob, json, sys

L, R = sys.argv[1], {}
for g in ("floor", "stairs", "down", "block"):
  D = [json.load(open(f)) for f in sorted(glob.glob(f"logs/stairs_runs/mapattack/{L}_{g}_s*.json"))]
  if not D: continue
  R[g] = {k: [[round(sum(d[k][i][j] for d in D) / len(D), 1) for j in range(len(D[0][k][0]))] for i in range(3)] for k in D[0]}
  names = ["right", "too low", "too high", "step seen too far", "step seen too near", "step not seen", "ghost block", "ghost hole"]  # the seven after "right" are near vs1's training
  near, new = [k for k in R[g] if k in names[1:]], [k for k in R[g] if k not in names]
  mean = lambda ks, i: "%5.1f" % (sum(x for k in ks for x in R[g][k][i]) / max(1, sum(len(R[g][k][i]) for k in ks))) if ks else "    -"
  w = max((x, k) for k in R[g] for x in R[g][k][0])
  print(f"MAPATTACK {L} {g:6s} fell/crossed %: right map {mean(['right'], 0)} /{mean(['right'], 1)} | near vs1's training {mean(near, 0)} /{mean(near, 1)} | never met {mean(new, 0)} /{mean(new, 1)} | worst {w[1]} {w[0]:.0f} ({len(D)} seeds)")
json.dump(R, open(f"logs/stairs_runs/mapattack/{L}.json", "w"))
