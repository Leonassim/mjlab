# Recipes

One file per training, readable from top to bottom, nothing inherited.

- `walk.env`: walking from scratch on flat ground, in one run.

Launch (rtx4080): `STAIRS_ENV=$PWD/scripts/recipes/walk.env bash scripts/stairs/train_s50.sh <tag>`, with the flags of the training sheets.

Before changing or launching one:

- `bash scripts/learn/smoke.sh walk`: it builds, exports and learns one iteration.
- `bash scripts/recipes/compare.sh <a.env> <b.env>`: what differs between two recipes, in the configuration and in what 12 robots live, signal by signal. About a minute.
- `python scripts/recipes/prune.py <recipe> <out.txt>`, then `prune_behave.py`: settings that change nothing. Read the list before removing any: the 5 s of life it checks
  never reach the joint speed limits, one second on a leg or the end of an episode.
