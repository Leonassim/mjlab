# Stairs teacher verdicts (scripts/stairs/verdict.py, from the mc_mujoco bench loop)

Scores no-fall/platform of 12 (5-6 cm: of 2). Real CoM = chest -3.7 cm. Steps = landings before the first tread; overhang = descent sole past the nosing, median cm.

| run | last ckpt | benched | 2-4 cm | real CoM | 5-6 cm | steps | overhang | verdict |
|---|---|---|---|---|---|---|---|---|
| tSeA | 25000 | 4 | 6/4 | - | 2/0 | - | - | **STALL** |
| tSeA17 | 22000 | 5 | 8/7 | - | - | - | - | **STALL** |
| tSeA17s7 | 20000 | 3 | 11/7 | - | - | - | - | **EARLY** |
| tSeAC | 27000 | 3 | 7/5 | 11/9 | - | - | - | **EARLY** |
| tSeAF | 27000 | 3 | 10/5 | 11/7 | 1/0 | 62 | - | **EARLY** |
| tSeAL | 27000 | 3 | 4/4 | - | 2/0 | - | - | **EARLY** |
| tSeO2 | 25000 | 1 | 8/4 | 7/3 | 1/0 | 56 | - | **EARLY** |
| tSeT | 20000 | 2 | 5/1 | - | - | - | - | **EARLY** |
| tSeT7 | 19000 | 1 | 7/4 | - | - | - | - | **EARLY** |
