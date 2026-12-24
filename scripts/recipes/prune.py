"""prune.py <recipe.env> <out.txt>: which of a recipe's settings change nothing. For each one: is it read anywhere in the code, is it read while the training runs
(kept, whatever the comparison says), and does removing it leave resolve.py's text identical."""
import concurrent.futures as cf, os, re, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
dump = lambda extra="": subprocess.run(["bash", "-c", f"cd {R}; source scripts/stairs/common.sh; stairs_env {sys.argv[1]}; {extra} .venv/bin/python scripts/recipes/resolve.py 2>/dev/null | grep ' = '"], capture_output=True, text=True).stdout
env = subprocess.run(["bash", "-c", f"cd {R}; source scripts/stairs/common.sh; stairs_env {sys.argv[1]}; env | grep '^RHPS1_\\|^MJLAB_'"], capture_output=True, text=True).stdout
S = dict(l.split("=", 1) for l in sorted(env.splitlines())); S.pop("RHPS1_RECIPE", None)
code = {f: f.read_text() for f in (R / "src/mjlab").rglob("*.py")}
def where(k):  # files that read it, directly or through the task's own prefix
  short = [k] + [k[len(p):] for p in ("RHPS1_STAIRS_", "RHPS1_VIS_") if k.startswith(p)]
  if k.startswith("RHPS1_STAIRS_W_"): short.append(k[len("RHPS1_STAIRS_W_"):])
  hits, live = [], False
  for f, s in code.items():
    for q in short:
      for x in re.finditer(rf"""["']{re.escape(q)}["']""", s):
        line = s[s.rfind("\n", 0, x.start()) + 1:s.find("\n", x.start())]
        if ("environ" in line or "_env(" in line or "w(" in line or "getenv" in line or re.match(r"\s*\(?\(", line)): hits.append(f.name); live |= line.startswith("    ") and "environ" in line
  if any(k.startswith(p) and p + "{" in "".join(code.values()) for p in ("RHPS1_SERIES_K_", "RHPS1_SERIES_DAMP_")): hits.append("env_cfgs.py")
  return sorted(set(hits)), live
base = dump(); assert base.count("\n") > 500, "resolve.py failed"
assert dump() == base, "resolve.py is not repeatable"
def test(k):
  h, live = where(k); same = dump(f"unset {k};") == base
  return k, S[k], h, live, same
with cf.ThreadPoolExecutor(int(os.environ.get("PRUNE_J", "4"))) as ex: rows = list(ex.map(test, S))
with open(sys.argv[2], "w") as o:
  for k, v, h, live, same in rows:
    verdict = "NOT READ" if not h and same else "NO EFFECT" if same and not live else "KEEP (read while running)" if same else "KEEP"
    o.write(f"{verdict:26s} {k}={v}   [{', '.join(h)}]\n")
from collections import Counter
print(len(S), "settings,", dict(Counter(l.split("  ")[0].strip() for l in open(sys.argv[2]))))
