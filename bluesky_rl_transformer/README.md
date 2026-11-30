# bluesky_rl_transformer, branch `final-ma`: the final multi-agent method

This branch holds only the code of the final multi-agent (MA) method of the competition and its evaluation.
The training code, the single-agent path and the study code (JEPA, world model, learned shields) are not in this
branch. They are in commit `ea0c114` of this branch (and before), and in the branches `final-sa` and
`AI4REAL-NET-Competition`.

## Method

1. **Policy.** A Transformer over lidar rays and tokens (other aircraft, restricted areas, sector edge, last
   actions). It was trained in the single-agent environment only. File: `models/sa_route_ft_final.pt`. In the MA
   environment, each aircraft uses the same weights.
2. **Route.** A planner gives each aircraft the shortest path around the restricted areas (`rl_tf/route.py`). The
   policy requests a heading relative to the bearing of the next route point.
3. **Shield.** At each decision (10 s) and for each aircraft, rules test the requested heading against the
   restricted areas, the sector edge and the predicted tracks of the other aircraft. If the test fails, the shield
   flies the nearest heading that passes (`rl_tf/heading_mask.py`, `rl_tf/envs.py`).

The name of the final set of shield values is GRAB_s10p6_k15. These values are the defaults in the code.

## Run

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --workers 16 --name s42_ma_final --wandb off
```

This flies the official protocol (1000 episodes of seed 42, 10 aircraft per episode) with the final model and the
final shield. `--seed` and `--episodes` select other scenarios. Each shield value has a flag for ablation runs, for
example `--heading-mask 0` (policy with no shield) or `--mask-rescue 0`; `--help` lists the 34 flags.

Result file: `results/NAME_competition_ma.json` (mean values and one row per flight).

## Files

| File | Content |
|---|---|
| `scripts/competition_eval.py` | The competition protocol with several worker processes; result file and table. |
| `rl_tf/envs.py` | `FlightEnv`: geometry, action mapping, route rules, shield, counts per flight. `ObsBuilder`: model input. |
| `rl_tf/heading_mask.py` | The shield: table of the settings (`FLAGS`), heading tests, choice of the heading, trap fallback. |
| `rl_tf/route.py` | Shortest path around the restricted areas. |
| `rl_tf/lidar.py` | Lidar rays and tokens from the exact simulator geometry. |
| `rl_tf/networks.py` | The policy network. |
| `rl_tf/common.py` | Helper functions (policy call, result table, JSON). |
| `rl_tf/submission.py` | Adapter for the official script `scripts/evaluate_competition.py` (repo root). |
| `tests/run_tests.py` | Unit tests with no simulator: `python -m tests.run_tests` (about 80 seconds on the login node). |
| `FINAL_MA.md` | Results, proofs and known limits of the final set. |

`rl_tf/lidar.py`, `networks.py`, `common.py` and `route.py` are byte-equal to the files of branch `final-sa`. They
also hold code that only the training uses.
