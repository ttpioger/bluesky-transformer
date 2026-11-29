# Final multi-agent (MA) design — 2026-11-29 (update 23:50)

Code: this branch (`final-ma`), the same shield code as snapshot `tpioger/jepa/snap/j20` (tested runs).
j20 = j17 + NX2 option (off) + goal rescue flag `--mask-rescue`. With the new flags off, j20 gives the same flights as j17.
Policy model: `models/sa_route_ft_final.pt` (the SA model, no MA training).
Shield: set GRAB_s10p6_k15 = L5OB_N52_T52 + goal rescue:
- `--mask-area-goal 2 --mask-cross-share 1.0 --mask-cross-persist 6` (area crossing toward the goal; existing code),
- `--mask-rescue 1.5` (new: cross an area when the route is off or no plan exists).

## Run (seed 42, 1000 episodes)

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --model models/sa_route_ft_final.pt --env ma --seed 42 --episodes 1000 --workers 16 \
  --heading-mask 1 --mask-shadow 0 --mask-free-n 0 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-pref-nm 7 --mask-pref-req 1 --mask-intent 2 --mask-margin-km 0.5 --mask-route-km 5 --mask-route-budget 0.8 --mask-route-guard 2 --mask-deadend-km 25 --mask-tight 2 --mask-route-oneway-km 30 --mask-goal-slow 1 --mask-area-goal 2 --mask-cross-share 1.0 --mask-cross-persist 6 --mask-oneway-orbit 1 --mask-trap-rules 2 --mask-trap-los-nm 5.2 --mask-orbit-break 6 --mask-orbit-hold 12 --mask-orbit-guard 1 --mask-orbit-sticky 1 --mask-orbit-deadline 0.8 --mask-orbit-clear-km 30 --mask-near-nm 5.2 --mask-near-floor-nm 5.03 --mask-rescue 1.5 \
  --name s42_ma_final --wandb off
```

## Results (seed 42, job 214336, gpu16, paired on one node)

| set | clean % | goal % | intr | area | sector | time s |
|---|---|---|---|---|---|---|
| L5OB_N52_T52 (previous final) | 99.27 | 99.85 | 0.0000 | 0.0068 | 0.0007 | 985 |
| GRA_s10p6 (fallback, no new code) | 99.28 | 100.00 | 0.0000 | 0.0098 | 0.0006 | 983 |
| GRAB_s10p6_k15 (FINAL) | 99.27 | 100.00 | 0.0000 | 0.0100 | 0.0006 | 983 |

Choice made on seeds 7 / 11 (hail-mary jobs 213947 / 213948), written down before the seed-42 run.
Tuning on seeds 13 / 17 (jobs 211909 / 211910). See `report/` on branch `report`.
The JEPA study code (rl_tf/aux_*.py, tests_aux/) is in this branch; the final set does not use it.
