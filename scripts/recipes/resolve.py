"""resolve.py: everything the exported settings decide before a training starts, as one sorted text: environment and learner configurations, constants of the
task's modules. Two settings files that print the same text start the same training. Used by prune.py."""
import dataclasses, enum, functools, hashlib, sys, types
from pathlib import Path
import numpy as np
import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

T, out, seen = "Mjlab-Tracking-Flat-RHPS1-Copy-V3-Start", [], set()

def walk(p, x, depth=0):
  if depth > 14: return
  if dataclasses.is_dataclass(x) and not isinstance(x, type):
    for f in dataclasses.fields(x): walk(f"{p}.{f.name}", getattr(x, f.name), depth + 1)
  elif isinstance(x, dict):
    for k in x: walk(f"{p}[{k}]", x[k], depth + 1)
  elif isinstance(x, (list, tuple)):
    for i, v in enumerate(x): walk(f"{p}[{i}]", v, depth + 1)
  elif isinstance(x, functools.partial): walk(p + ".func", x.func, depth + 1); walk(p + ".kw", x.keywords, depth + 1)
  elif isinstance(x, types.FunctionType):
    out.append(f"{p} = {x.__module__}:{x.__qualname__}")
    for i, c in enumerate(x.__closure__ or ()):
      try: walk(f"{p}<{i}>", c.cell_contents, depth + 1)
      except ValueError: pass
  elif isinstance(x, (int, float, str, bool, type(None), enum.Enum)): out.append(f"{p} = {x!r}")
  elif isinstance(x, np.ndarray): out.append(f"{p} = array {hashlib.md5(x.tobytes()).hexdigest()}")
  elif isinstance(x, type): out.append(f"{p} = {x.__module__}:{x.__qualname__}")
  elif isinstance(x, (slice, Path)): out.append(f"{p} = {x!r}")
  else: out.append(f"{p} = <{type(x).__name__}>")

cfg = load_env_cfg(T); walk("env", cfg); walk("rl", load_rl_cfg(T))
spec = cfg.scene.entities["robot"].spec_fn(); m = spec.compile()
for k in ("body_mass", "body_ipos", "body_inertia", "dof_armature", "jnt_range", "geom_size", "geom_friction", "geom_solref", "tendon_range"): out.append(f"model.{k} = {hashlib.md5(np.asarray(getattr(m, k)).round(9).tobytes()).hexdigest()}")
for name, mod in sorted(sys.modules.items()):
  if name.startswith(("mjlab.tasks.tracking.config.rhps1", "mjlab.asset_zoo.robots.RHPS1", "mjlab.actuator")) and mod is not None:
    for k, v in sorted(vars(mod).items()):
      if k.lstrip("_").isupper() and not isinstance(v, (types.ModuleType, type)): walk(f"{name}.{k}", v, 8)
print("\n".join(sorted(out)))
