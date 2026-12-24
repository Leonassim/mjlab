#!/usr/bin/env bash
# queue.sh "<VAR=VAL ...> <tag> <verify.sh arguments after the tag>" ...: waits for each checkpoint mean on git, in order (16 h each at most), and verifies it.
# One line per policy at the end, the usual details in logs/verify/<date>-<label>.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
for x in "$@"; do
  read -r -a w <<< "$x"; e=(); while [[ ${w[0]} == *=* ]]; do e+=("${w[0]}"); w=("${w[@]:1}"); done
  for _ in 1 2; do env "${e[@]}" bash scripts/verify/when_ready.sh "${w[@]}" > "logs/verify/queue_${w[0]}.txt" 2>&1; grep -q "never arrived" "logs/verify/queue_${w[0]}.txt" || break; done
  echo "== ${w[*]} ${e[*]}"; grep -E "^(policy|VERDICT|FIELDDIAG|QP)|$(echo "${w[2]}")" "logs/verify/queue_${w[0]}.txt" | sort -u | cut -c1-200 | head -12
done
