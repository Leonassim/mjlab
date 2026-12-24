#!/usr/bin/env bash
# when_ready.sh <tag> <verify.sh arguments after the tag>: waits for a checkpoint mean on git (10 h at most), then verifies it once.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."; T=$1; shift
for _ in $(seq 200); do git fetch -q 2>/dev/null; git cat-file -e origin/main:checkpoints/rhps1/$T/policy.onnx 2>/dev/null && break; sleep 180; done
git cat-file -e origin/main:checkpoints/rhps1/$T/policy.onnx 2>/dev/null || { echo "$T never arrived"; exit 1; }
mkdir -p logs/verify/ck; git archive origin/main checkpoints/rhps1/$T | tar x -C logs/verify/ck; export CKROOT=$PWD/logs/verify/ck/checkpoints/rhps1  # not in the work tree: an untracked copy blocks the next merge
[ -f scripts/stairs/${3:-pn1}.env ] || { echo "no recipe $3"; exit 1; }
exec bash scripts/verify/verify.sh $T "$@"
