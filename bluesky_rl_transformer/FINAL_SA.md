# Final single-agent (SA) design — 2026-11-29

Code: this branch (`final-sa`), the same code as snapshot `tpioger/hm/snap/sa2_f15` (tested runs).
Policy model: `models/sa_route_ft_final.pt` (in this branch).
Shield: set SNga4sgx + I1 (tag G1x).

## Run (seed 42, 1000 episodes)

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --model models/sa_route_ft_final.pt --env sa --seed 42 --episodes 1000 --workers 1 \
  --heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-route-km 3 --mask-look-s 30 --mask-look-km 25 --mask-via-s 300 --mask-goal-cut 2 --mask-far-fb 1 --mask-near-nm 5.2 --mask-near-floor-nm 5.03 --mask-via-plan 1 --mask-area-goal 2 --mask-route-guard 2 --mask-route-budget 0.8 --mask-seg 1 --mask-goal-slow 1 --mask-cross-share 1.0 --mask-trap-rules 6 --mask-trap-los-nm 5.2 \
  --name s42_sa_final --wandb off
```

## Results (seed 42, job 195769, paired on one node)

| set | clean % | goal % | intr | area | sector | time s |
|---|---|---|---|---|---|---|
| SNga4sgx (reference) | 88.9 | 100.0 | 0.128 | 0.008 | 0.000 | 1009 |
| SNga4sgx + I1 (final) | 88.9 | 100.0 | 0.127 | 0.010 | 0.000 | 1007 |

Choice made on seeds 7 / 11 (job 195772) and confirmed on 8 fresh seeds (job 193789, 195370). See `report/` on branch `report-material`.
