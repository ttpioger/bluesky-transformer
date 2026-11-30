# Final multi-agent (MA) method: results, proofs, limits

Policy model: `models/sa_route_ft_final.pt` (the single-agent model, no MA training).
Shield: set GRAB_s10p6_k15. Its values are the defaults of `rl_tf/heading_mask.py` (table `FLAGS`).

## Run (seed 42, 1000 episodes)

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --workers 16 --name s42_ma_final --wandb off
```

The tested code of the reported results is commit `bf6896c` (snapshot `tpioger/jepa/snap/j20`), with a line of 36
shield flags (see that commit). The code of this branch gives the same flights with no shield flag (section "Proofs").

## Results (seed 42, job 214336, node gpu16, AMD EPYC 7543)

| set | clean % | goal % | intr | area | sector | time s |
|---|---|---|---|---|---|---|
| L5OB_N52_T52 (previous final) | 99.27 | 99.85 | 0.0000 | 0.0068 | 0.0007 | 985 |
| GRA_s10p6 (fallback) | 99.28 | 100.00 | 0.0000 | 0.0098 | 0.0006 | 983 |
| GRAB_s10p6_k15 (FINAL) | 99.27 | 100.00 | 0.0000 | 0.0100 | 0.0006 | 983 |

Choice made on seeds 7 / 11 (jobs 213947 / 213948), written down before the seed-42 run.
Tuning on seeds 13 / 17 (jobs 211909 / 211910). See branch `report`.
Flags of the two other sets, from the defaults: L5OB_N52_T52 = `--mask-area-goal 1 --mask-rescue 0`;
GRA_s10p6 = `--mask-rescue 0`.
