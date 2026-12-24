"""prune_behave.py <recipe.env> <prune.py's output> <out.txt>: among the settings that change the configuration, which change nothing in what the robots live on this
task (behave.py)? Two groups come out: needed here, and only useful elsewhere (stairs, obstacles). Settings of the learner itself are kept without a test."""
import concurrent.futures as cf, os, re, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
LEARNER = ("RHPS1_BOUND", "RHPS1_KL", "RHPS1_LR", "RHPS1_TGT_VIB", "RHPS1_AUTO_STD", "RHPS1_REWARD_FLOOR", "RHPS1_MIRROR", "RHPS1_SYM", "RHPS1_VALUE", "RHPS1_LEGS_ONLY", "RHPS1_SCAN_ENC")
def run(extra=""):
  t = subprocess.run(["bash", "-c", f"cd {R}; source scripts/stairs/common.sh; stairs_env {sys.argv[1]}; export RHPS1_STAIRS_LVL_FILE=; {extra} .venv/bin/python scripts/recipes/behave.py 2>&1"], capture_output=True, text=True).stdout
  m = re.search(r"FINGERPRINT (\w+)", t)
  return m[1] if m else "crash"
rows = [l for l in open(sys.argv[2]) if l.startswith("KEEP")]; keys = [re.search(r"(\w+)=", l)[1] for l in rows]
base = run(); assert base != "crash"
def test(k): return k, "learner" if k.startswith(LEARNER) else {base: "elsewhere", "crash": "needed (crash without)"}.get(run(f"unset {k};"), "needed")
with cf.ThreadPoolExecutor(int(os.environ.get("PRUNE_J", "6"))) as ex: res = dict(ex.map(test, keys))
val = {k: l.split("=", 1)[1].rsplit("   [", 1)[0] for k, l in zip(keys, rows)}
drop = [k for k, v in res.items() if v == "elsewhere"]
allgone = run("".join(f"unset {k};" for k in drop)) == base
with open(sys.argv[3], "w") as o:
  for k in sorted(keys, key=lambda k: (res[k], k)): o.write(f"{res[k]:22s} {k}={val[k]}\n")
from collections import Counter
print(dict(Counter(res.values())), "| all the 'elsewhere' ones removed together, same life:", allgone)
