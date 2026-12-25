"""scan_std.py <in.pt> <out.pt> [std=0.03]: a walk that never saw an obstacle leaves the 325 map channels with the smallest std the normaliser allows, and the first block would then
read as 8 sigma. Set them (actor and critic) to the std of a policy that climbs. Weights unchanged: at the start the policy listens to the map three times less."""
import sys
import torch

c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
for part in ("actor_state_dict", "critic_state_dict"):
  d = c[part]; k = next(k for k in d if k.endswith("normalizer._std")); std = d[k].flatten(); low = (std < 0.0151).long()
  run, best = 0, (0, 0)
  for i, x in enumerate(low.tolist()):
    run = run + 1 if x else 0; best = max(best, (run, i + 1))
  n, end = best; assert n >= 325, f"{part}: no block of 325 quiet channels (longest {n})"
  a = end - 325 if part.startswith("actor") else end - n; b = a + 325
  print(f"{part}: channels {a}-{b - 1} of {len(std)}, quiet run of {n}, std {std[a:b].min():.4f}-{std[a:b].max():.4f} -> {s}")
  assert n < 335 or part.startswith("actor"), "critic: the quiet run is longer than the map, give its place by hand"
  d[k].view(-1)[a:b] = s; d[k.replace("_std", "_var")].view(-1)[a:b] = s * s
torch.save(c, sys.argv[2])
