# Figures and videos (2026-11-30, job 217830; smoke 217818)

Built with `tools/report_viz.sh` and `tools/record_final.py` (a copy of `scripts/record_snapshots.py` that adds the
panels `cli` = policy + final shield and `cli_zero` = final shield with the policy output 0).
Policy: `sa_route_ft_final.pt`. SA shield: final SA flags (snapshot sa2_f15). MA shield: GRAB_s10p6_k15 (snapshot j20).
Scenario seeds come from a scan (`scan_*.txt`): seeds where the panels differ first, then the most traps.
These are single scenarios for illustration. The scored numbers are in `THREE_SEED_TABLES.md`.

| File | Panels | Per-scenario result (clean flights / area entries) |
|---|---|---|
| `shield_sa_seed{7,18,25}` | policy only / shield only / policy + final shield | all 1/1 clean in all panels (the paths differ) |
| `shield_ma_seed2` | same, MA, 10 aircraft | 9/10, 10/10, 10/10 |
| `shield_ma_seed9` | same | 9/10 (area 1), 10/10, 10/10 |
| `shield_ma_seed12` | same | 8/10 (area 6), 10/10, 9/10 (area 1) |
| `train_sa_seed{5,8,18}` | policy after each training stage, no shield: stage 1 `soft_c2`, stage 2 `c2L` 24 M steps, stage 3 `lrd_avg5`, final `route_ft` | seed 5: stage 1 has an intrusion (0/1), later stages 1/1; seed 18: stages 1 and 2 enter an area (0/1), stage 3 and final 1/1; seed 8: all 1/1 |

`*_final.png` = full tracks at the end (for the report). `videos/*.gif` = animation.
Arrows: light grey = heading the policy asked for; green = executed, no change; orange = the shield moved it;
red = trap fallback. Magenta dot = route point. Circle = 2.5 NM (two circles touch = loss of separation).

`val_sa_chain.png` / `.txt`: validation during training (seeds 7 and 11, 100 episodes each; W&B runs
`sa_v2m_soft_c2L` 36 M steps, `sa_v2m_soft_c2L_lrd` 8 M steps, `sa_route_ft` 2 M steps). Each stage starts at 0 on
the x axis. These are training validation numbers, not competition metrics. Run `sa_v2m_soft_c2` has no validation records.
Chain: soft_c2 -> soft_c2L (best 24.0 M) -> soft_c2L_lrd (avg5 of 8 M) -> route_ft (2 M) = `sa_route_ft_final.pt`.

## Lidar-ray videos (job 217945; smoke 217940; `tools/report_rays.sh`, `--rays m0 --ray-step 4`)

Same three panels (policy only / shield only / policy + final shield). The policy-only panel also draws every 4th
lidar ray of each controlled aircraft: red = hits an area, purple = hits the sector edge, orange = hits an aircraft
(2.5 NM disc), grey = no hit. The rays are read only; the flights do not change. `rays_*_final.png` has no rays.

| File | Type | Clean flights: policy only / shield only / policy + shield |
|---|---|---|
| `rays_sa_seed18` | good | 1/1, 1/1, 1/1 |
| `rays_sa_seed10` | bad | 0/1 (1 intrusion) in all three panels |
| `rays_sa_seed17` | bad | 0/1 (1 intrusion) in all three panels |
| `rays_ma_seed1` | good | 10/10, 10/10, 10/10 |
| `rays_ma_seed12` | bad | 8/10 (area 5), 10/10, 9/10 (area 1) |

SA seeds 10 and 17 have the same intrusion in all panels. The GIF frames show its cause: the controlled aircraft
starts inside the 2.5 NM disc of an intruder (the panel title shows "LoS 1" at t = 0 s, before the first action, and
the count does not rise later). In the policy-only panel of seed 10, all rays hit that disc at t = 0-40 s (ring of
orange dots). So these two seeds are not shield failures: they start in conflict, and no method can avoid the
intrusion. (Checked on the laptop from frames 0, 1, 2, 3, 5, 8 of each GIF, 2026-11-30.)
MA seed 12, policy only: area 5 in this job (gpu19) and 6 in job 217830 (gpu39). The node changes the flight.

## Table seeds 7 / 11 / 42, first episode (job 218044; `tools/report_eval.sh`)

Same three panels and lidar rays as above. Episode 0 of the scenario stream of each table seed.
| File | Clean flights: policy only / shield only / policy + shield |
|---|---|
| `eval_sa_seed7` | 1/1, 1/1, 1/1 |
| `eval_sa_seed11` | 1/1, 0/1 (1 area entry), 1/1 |
| `eval_sa_seed42` | 1/1, 1/1, 1/1 |
| `eval_ma_seed7` | 10/10, 10/10, 10/10 |
| `eval_ma_seed11` | 10/10, 10/10, 10/10 |
| `eval_ma_seed42` | 10/10, 10/10, 10/10 |
One episode does not show the table averages: in these six episodes the policy alone is already clean. Only the paths differ.
