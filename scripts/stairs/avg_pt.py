"""avg_pt.py <name> <checkpoint>...: mean actor and critic of checkpoints/rhps1/<run>_<it>/model_<it>.pt, to resume from a mean.

Iteration, optimizer and infos come from the last one. Checks the actor against <name>/policy.onnx (avg_onnx.py, same list)."""
import pathlib, sys
import numpy as np, onnx, torch
from onnx import numpy_helper as h
R = pathlib.Path(__file__).parents[2] / "checkpoints/rhps1"; name, L = sys.argv[1], sys.argv[2:]
load = lambda c: torch.load(R / c / f"model_{c.split('_')[-1]}.pt", map_location="cpu", weights_only=False)
o = load(L[-1]); it = L[-1].split("_")[-1]; acc = {}
isd = lambda v: isinstance(v, dict) and v and all(isinstance(x, torch.Tensor) for x in v.values())
for c in L:
  x = load(c)
  for k in o:
    if isd(o[k]):
      for n, t in x[k].items():
        if t.is_floating_point(): acc[k, n] = acc.get((k, n), 0) + t.double() / len(L)
for (k, n), t in acc.items(): o[k][n] = t.to(o[k][n].dtype)
a = {i.name: h.to_array(i) for i in onnx.load(R / name / "policy.onnx").graph.initializer}["policy.mlp.0.weight"]
d = float(np.abs(o["actor_state_dict"]["mlp.0.weight"].numpy() - a).max()); assert d < 1e-5, d
torch.save(o, R / name / f"model_{it}.pt")
print(name, "iter", o["iter"], "std", [round(float(t.mean()), 3) for n, t in o["actor_state_dict"].items() if "std_param" in n], "onnx diff", d)
