"""sym_onnx.py <in.onnx> <out.onnx>: the same policy made exactly symmetric: mean of its action and of the mirror of its action in the mirrored situation. Needs the recipe of the policy in the environment
(stairs_env), for the order of its inputs. Prints how far the policy was from symmetric."""
import sys
import numpy as np, onnx, torch
from onnx import helper as H, numpy_helper as NH, compose, TensorProto as TP
torch.set_num_threads(2)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.config.rhps1 import rl_ext as X

K = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start"; c = load_env_cfg(K); c.commands["motion"].motion_file = "docs/bwc_motion_v3.npz"; c.scene.num_envs = 32
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=c, device="cpu"), clip_actions=12.0); sp = X._build(env)
po, so = (x.numpy() for x in sp["groups"]["actor"]); pa, sa = (x.numpy() for x in sp["actions"])
m = onnx.load(sys.argv[1]); g = m.graph; ini = {i.name for i in g.initializer}; inp = [i for i in g.input if i.name not in ini]; print("inputs", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in inp], "outputs", [o.name for o in g.output])
iobs = next(i for i in inp if i.type.tensor_type.shape.dim[-1].dim_value == len(po)); oact = next(o for o in g.output if o.type.tensor_type.shape.dim[-1].dim_value == len(pa))
b = compose.add_prefix(m, "mir_"); mb = b.graph
drop = lambda nodes, out: nodes
g.initializer.extend([*mb.initializer, NH.from_array(po.astype(np.int64), "sym_po"), NH.from_array(so.astype(np.float32)[None], "sym_so"), NH.from_array(pa.astype(np.int64), "sym_pa"), NH.from_array(sa.astype(np.float32)[None], "sym_sa"), NH.from_array(np.array(0.5, np.float32), "sym_half")])
nodes = list(g.node); raw = oact.name + "_raw"
for n in nodes:
  for k, o in enumerate(n.output):
    if o == oact.name: n.output[k] = raw
  for k, i in enumerate(n.input):
    if i == oact.name: n.input[k] = raw
pre = [H.make_node("Gather", [iobs.name, "sym_po"], ["sym_o1"], axis=-1), H.make_node("Mul", ["sym_o1", "sym_so"], ["mir_" + iobs.name])] + [H.make_node("Identity", [i.name], ["mir_" + i.name]) for i in inp if i.name != iobs.name]
post = [H.make_node("Gather", ["mir_" + oact.name, "sym_pa"], ["sym_a1"], axis=-1), H.make_node("Mul", ["sym_a1", "sym_sa"], ["sym_a2"]), H.make_node("Add", [raw, "sym_a2"], ["sym_a3"]), H.make_node("Mul", ["sym_a3", "sym_half"], [oact.name])]
del g.node[:]; g.node.extend(pre + nodes + list(mb.node) + post); onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
import onnxruntime as ort
A, S = ort.InferenceSession(sys.argv[1]), ort.InferenceSession(sys.argv[2]); f = lambda s, o: np.concatenate([s.run([oact.name], {iobs.name: x[None].astype(np.float32), **{i.name: np.zeros([d.dim_value or 1 for d in i.type.tensor_type.shape.dim], np.float32) for i in inp if i.name != iobs.name}})[0] for x in o])
env.reset(); obs = env.get_observations(); O = []
for t in range(300):
  o = obs["actor"].numpy()
  if t > 100 and t % 20 == 0: O.append(o.copy())
  obs, *_ = env.step(torch.from_numpy(f(A, o)))
O = np.concatenate(O); a = f(A, O); am = f(A, O[:, po] * so)[:, pa] * sa; s = f(S, O); sm = f(S, O[:, po] * so)[:, pa] * sa
print(f"SYMNET difference between left and right of the same situation, share of the spread of the actions: before {np.sqrt(((a - am) ** 2).mean()) / a.std(0).mean():.2f}, after {np.sqrt(((s - sm) ** 2).mean()) / s.std(0).mean():.4f}")
