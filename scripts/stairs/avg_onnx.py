"""avg_onnx.py <name> <checkpoint> <checkpoint>...: mean of the weights of neighbouring policies, checkpoints/rhps1/<name>/policy.onnx."""
import pathlib, sys
import numpy as np, onnx
from onnx import numpy_helper as h
R = pathlib.Path(__file__).parents[2] / "checkpoints/rhps1"
ms = [onnx.load(R / c / "policy.onnx") for c in sys.argv[2:]]
ini = [{i.name: h.to_array(i) for i in m.graph.initializer} for m in ms]
for i in ms[0].graph.initializer:
  a = h.to_array(i)
  if a.dtype.kind == "f" and a.size > 1:
    assert all(x[i.name].shape == a.shape for x in ini), i.name
    i.CopyFrom(h.from_array(np.mean([x[i.name] for x in ini], 0, dtype=np.float64).astype(a.dtype), i.name))
(R / sys.argv[1]).mkdir(exist_ok=True); onnx.save(ms[0], R / sys.argv[1] / "policy.onnx"); print("saved", sys.argv[1], len(ms))
