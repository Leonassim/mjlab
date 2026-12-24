#!/usr/bin/env bash
# compare.sh <a.env> <b.env>: do two recipes make the same training? Lines that differ in the resolved configuration, then the life of 12 robots, term by term.
source "$(dirname "${BASH_SOURCE[0]}")/../stairs/common.sh"; cd "$REPO"; T=$(mktemp -d)
for i in 1 2; do ( stairs_env "${!i}"; export RHPS1_STAIRS_LVL_FILE=; .venv/bin/python scripts/recipes/resolve.py 2>/dev/null | grep ' = ' > $T/$i.txt; BH_DUMP=$T/$i.pt .venv/bin/python scripts/recipes/behave.py > $T/$i.log 2>&1 ) & done; wait
echo "configuration: $(diff $T/1.txt $T/2.txt | grep -c '^[<>]') lines differ"; diff $T/1.txt $T/2.txt | grep '^[<>]' | grep -v 'commands\[motion\].stairs' | cut -c1-170 | head -${DIFF_LINES:-60}
.venv/bin/python - $T <<'P'
import sys, torch
a, b = (torch.load(f"{sys.argv[1]}/{i}.pt") for i in (1, 2))
for k in sorted(set(a) | set(b)):
  x, y = a.get(k), b.get(k)
  if x is None or y is None:
    v = x if x is not None else y
    if v.abs().max() > 0: print(f"only in {'first' if x is not None else 'second'}: {k}, largest {v.abs().max():.3g}")
  elif x.shape != y.shape or not torch.equal(x, y): print(f"differs: {k}, first at step {int((x != y).flatten(1).any(1).nonzero()[0]) if x.shape == y.shape else '-'}")
print("compared", len(a), "and", len(b), "signals")
P
