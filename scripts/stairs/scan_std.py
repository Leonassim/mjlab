"""scan_std.py <in.pt> <out.pt> [std=0.03]: a walk that hardly saw an obstacle leaves the 325 map channels with a very small std in the normaliser, and an 8 cm block would then read as
5 to 8 sigma. Set them (actor and critic) to the std of a policy that climbs. Weights unchanged: at the start the policy listens to the map less."""
import sys
import torch

PLACE = {"actor_state_dict": (1020, 1345), "critic_state_dict": (96, 473)}  # first map channel, size of the observation: ten instants of history, critic of pq1 (vp1.env)
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
for part, (a, size) in PLACE.items():
  d = c[part]; k = next(k for k in d if k.endswith("normalizer._std")); std = d[k].view(-1); b = a + 325
  assert len(std) == size, f"{part}: {len(std)} channels instead of {size}, check the place of the map"
  assert std[a:b].max() < s and std[a:b].max() < 3 * std[a:b].min(), f"{part}: std {std[a:b].min():.4f}-{std[a:b].max():.4f}, not a quiet map"
  print(f"{part}: channels {a}-{b - 1} of {size}, std {std[a:b].min():.4f}-{std[a:b].max():.4f} -> {s}")
  std[a:b] = s; d[k.replace("_std", "_var")].view(-1)[a:b] = s * s
torch.save(c, sys.argv[2])
