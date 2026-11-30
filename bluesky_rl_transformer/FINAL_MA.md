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

## Proofs (paired runs, 2026-11-30)

Each job flies the reference (REF, snapshot `tpioger/jepa/snap/j20` = commit `bf6896c`, with the 36 flags) and the
new code (NEW) on one node (AMD EPYC 7543). "Equal" means equal in 6 values of the flight row: goal reached, flight
time, intrusion events, restricted area events, sector exit events, return.

| job | NEW | scenarios | flights equal |
|---|---|---|---|
| 218159 | bug fixes (`ea0c114`) | seed 13, 40 episodes | 400 of 400 |
| 218188 | bug fixes (`ea0c114`) | seeds 13, 17, 2000 episodes each | 20 000 of 20 000; 19 990 of 20 000 |
| 218229 | simplify 1 (`6a230c2`) | seed 13, 120 episodes | 1200 of 1200 |
| 218273 | simplify 2 (`954a2fe`) | seed 13, 120 episodes | 1200 of 1200 |
| 218314 | simplify 3 (`7d42fc0`), no flag | seed 13, 120 episodes | 1200 of 1200 |
| 218346 | simplify 4 (`050fbc4`), no flag | seed 13, 120 episodes | 1200 of 1200 |
| 218402 | simplify 4 (`050fbc4`), no flag | seeds 13, 17, 2000 episodes each | 20 000 of 20 000; 19 990 of 20 000 |
| 219274 | simplify 5 (`84c3fd0`), no flag | seed 13, 120 episodes | 1200 of 1200 |

- The 10 flights of seed 17 that differ are episode 285. There REF drops one heading command (bug 1 below) and NEW
  sends it. The mean values of seed 17 are equal to two decimals (clean 98.91 %, goal 99.96 %).
- Jobs 218314, 218346, 218402 and 219274 also compare the fly-straight baseline: equal mean values.
- Mean values of job 218402: seed 13 clean 99.12 %, goal 99.98 %, 0 intrusions, 212 area events, 22 sector exits,
  flight time 996.6 s; seed 17 clean 98.91 %, goal 99.96 %, 0 intrusions, 306 area events, 18 sector exits,
  flight time 1002.7 s (20 000 flights each).
- Seed 42 was not flown again with the new code. The log of job 214336 has no dropped command, thus the same
  flights are expected on an EPYC 7543 node. This is not tested.
- Commits after `84c3fd0` change documents only. `rl_tf/submission.py` has no paired run.

## Bug fixes (commit `ea0c114`)

1. **Dropped heading command.** A heading between 0 and 0.0001 degrees was printed as `3.5e-05`. BlueSky does not
   read this text, so the aircraft kept its old heading for one decision (10 s). `hdg_command_fix` now moves the
   turn by a very small step until the text is readable. The row count `hdg_text_fixed` shows each use
   (1 use in 40 000 flights of seeds 13 and 17; 0 uses in the seed-42 log of job 214336).
2. **Non-finite action.** An action with NaN or infinity is now replaced by zero and counted (`act_nonfinite`).
   No tested flight had one.
3. **Result rows.** A fixed list of names selected the counts of the row, so new counts were lost.
   `metrics_row` now copies each number of the flight information.
4. **Shield flags.** `competition_eval.py` ignored the shield flags when no tagged option was given. It now uses them.

## Equal flights on other CPU types

The flights depend on the CPU type of the node. EPYC 7543 nodes (gpu14 to gpu29) and EPYC 9534 nodes (gpu30 to
gpu35) give different flights for about half of the flights (seed 13: 10 302 of 20 000 flights equal in 5 values).
The mean values stay near (seed 13: clean 99.12 % against 99.14 %). The cause is the code path that the numeric
libraries select for the CPU. With these five settings together, an EPYC 9534 node gives the flights of an
EPYC 7543 node (job 218189, 400 of 400 flights equal; no tested subset is sufficient; Xeon nodes are not tested):

```
export NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_KNL,AVX512_KNM,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL
export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 OPENBLAS_CORETYPE=ZEN ONEDNN_MAX_CPU_ISA=AVX2
```

The reported seed-42 results come from EPYC 7543 nodes.

## Known limits

- **Slow closure near two goals.** Seed 13, episode 1680, on EPYC 9534 nodes only: aircraft KL004 and KL009 get one
  intrusion each (trace job 218410). Their goals are about 5 NM apart. Both aircraft slow down and turn near
  their goals. The pair stays between 5.0 and 5.5 NM for 60 s. In this range the shield accepts a heading if its
  predicted distance is 5.03 NM or more. The real distance became 4.97 NM. The prediction uses a constant speed and
  the last commanded heading of the other aircraft. A larger floor would change the flights, so it is not changed.
- **Start inside a restricted area.** Some scenarios start an aircraft inside an area, or put its goal inside an
  area. The shield cannot prevent these events. In seed 13, 48 flights start inside an area and have an area
  event; they have 66 of the 212 area events.
- **Sector exits.** About 1 flight in 1000 leaves the sector (seed 13: 22 of 20 000).
