# Final multi-agent (MA) design — 2026-11-29

Code: this branch (`final-ma`), the same code as snapshot `tpioger/jepa/snap/j17` (tested runs).
Policy model: `models/sa_route_ft_final.pt` (the SA model, no MA training).
Shield: set L5OB_N52_T52 (final MA set + trap distance 5.2 NM + orbit breaker + near rule 5.2 / 5.03 NM).

## Run (seed 42, 1000 episodes)

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --model models/sa_route_ft_final.pt --env ma --seed 42 --episodes 1000 --workers 16 \
  --heading-mask 1 --mask-shadow 0 --mask-free-n 0 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-pref-nm 7 --mask-pref-req 1 --mask-intent 2 --mask-margin-km 0.5 --mask-route-km 5 --mask-route-budget 0.8 --mask-route-guard 2 --mask-deadend-km 25 --mask-tight 2 --mask-route-oneway-km 30 --mask-goal-slow 1 --mask-area-goal 1 --mask-oneway-orbit 1 --mask-trap-rules 2 --mask-trap-los-nm 5.2 --mask-orbit-break 6 --mask-orbit-hold 12 --mask-orbit-guard 1 --mask-orbit-sticky 1 --mask-orbit-deadline 0.8 --mask-orbit-clear-km 30 --mask-near-nm 5.2 --mask-near-floor-nm 5.03 \
  --name s42_ma_final --wandb off
```

## Results (seed 42, job 193942, paired on one node)

| set | clean % | goal % | intr | area | sector | time s | intr flights |
|---|---|---|---|---|---|---|---|
| old final set (F_SAref) | 99.24 | 99.88 | 0.0010 | 0.0076 | 0.0000 | 986 | 10 |
| L5OB_N52_T52 (final) | 99.23 | 99.86 | 0.0000 | 0.0075 | 0.0006 | 986 | 0 |

Choice made on seeds 7 / 11 (jobs 192734 / 192735). See `report/` on branch `report-material`.
The JEPA study code (rl_tf/aux_*.py, tests_aux/) is in this branch; the final set does not use it.
