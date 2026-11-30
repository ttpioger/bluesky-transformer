# Result note 2026-11-30: bug fixes and simplification of branch `final-ma`

Worktree: `/tudelft.net/staff-umbrella/rlml/bluesky_finalma/bluesky_rl_transformer` (branch `final-ma`, local commits,
no push). Full text: `FINAL_MA.md` in that worktree.

## Commits (newest first)

| commit | content | snapshot (`tpioger/finalma/snap/`) |
|---|---|---|
| `f6f65fb` | docs: proof row of job 219274 in FINAL_MA.md | - |
| `f3936de` | docs: README, FINAL_MA.md (proofs, bug fixes, CPU settings, limits); FINAL_EVAL.md removed | f6 |
| `84c3fd0` | simplify 5: one import line, two docstrings | f6 |
| `050fbc4` | simplify 4: shield method split into named steps | f5 |
| `7d42fc0` | simplify 3: final values are the defaults; short run command | f4 |
| `954a2fe` | simplify 2: unused options removed; multi agent only | f3 |
| `6a230c2` | simplify 1: training and study code removed | f2 |
| `ea0c114` | bug fixes | f1 |
| `bf6896c` | tested code (snapshot `tpioger/jepa/snap/j20`) | j20 |

## Run command of the new code (no shield flag; the final values are the defaults)

```
cd bluesky_rl_transformer
PYTHONPATH=.. python -m scripts.competition_eval --workers 16 --name NAME --seed 42 --episodes 1000 --wandb off
```

## Paired table (REF = j20 with 36 flags, NEW = new code; one job, one node, AMD EPYC 7543)

"Equal" = equal in 6 row values (goal reached, flight time, intrusion events, area events, sector exits, return).

| job | NEW | scenarios | flights equal | clean % REF / NEW | goal % | intr | area | sector | time s |
|---|---|---|---|---|---|---|---|---|---|
| 218188 | f1 | seed 13, 2000 ep | 20 000 of 20 000 | 99.12 / 99.12 | 99.98 | 0 | 212 | 22 | 996.6 |
| 218188 | f1 | seed 17, 2000 ep | 19 990 of 20 000 | 98.91 / 98.91 | 99.96 | 0 | 306 | 18 | 1002.7 |
| 218402 | f5, no flag | seed 13, 2000 ep | 20 000 of 20 000 | 99.12 / 99.12 | 99.98 | 0 | 212 | 22 | 996.6 |
| 218402 | f5, no flag | seed 17, 2000 ep | 19 990 of 20 000 | 98.91 / 98.91 | 99.96 | 0 | 306 | 18 | 1002.7 |
| 218229 | f2 | seed 13, 120 ep | 1200 of 1200 | 99.17 / 99.17 | 100.00 | 0 | 16 | 1 | 988.7 |
| 218273 | f3 | seed 13, 120 ep | 1200 of 1200 | 99.17 / 99.17 | 100.00 | 0 | 16 | 1 | 988.7 |
| 218314 | f4, no flag | seed 13, 120 ep | 1200 of 1200 | 99.17 / 99.17 | 100.00 | 0 | 16 | 1 | 988.7 |
| 218346 | f5, no flag | seed 13, 120 ep | 1200 of 1200 | 99.17 / 99.17 | 100.00 | 0 | 16 | 1 | 988.7 |
| 219274 | f6, no flag | seed 13, 120 ep | 1200 of 1200 | 99.17 / 99.17 | 100.00 | 0 | 16 | 1 | 988.7 |

- The intr, area and sector columns are event totals; REF and NEW are equal in each row.
- The 10 different flights of seed 17 are episode 285. REF drops one heading command there (traceback `txt2hdg`);
  NEW sends it (`hdg_text_fixed` 1). Flight times change by 0 to 16 s; no event changes.
- Fly-straight baseline of jobs 218314, 218346, 218402: equal mean values.
- Leaderboard (unofficial, seed 42): seed 13 would place 4 of 6, seed 17 would place 4 of 6, not matched.
- Result files: `tpioger/finalma/runs/pair_218402/new/results/NEW_s13_competition_ma.json`, `NEW_s17_...`;
  REF files in `tpioger/finalma/runs/pair_218402/results/`. Logs: `tpioger/finalma/logs/`.

## Seed 42

The new code was not flown on seed 42. The seed-42 log of job 214336 has no `txt2hdg` traceback. Thus the fix does
not act there, and the same flights are expected on an EPYC 7543 node. This is not tested.

## CPU type

EPYC 7543 (gpu14 to gpu29) and EPYC 9534 (gpu30 to gpu35) give different flights. Five settings together give the
EPYC 7543 flights on an EPYC 9534 node (job 218189, 400 of 400): see `FINAL_MA.md`, section "Equal flights on other
CPU types".

## Open decisions (user)

1. Push of `final-ma`.
2. Seed-42 run of the new code (snapshot f6) on an EPYC 7543 node.
3. Removal of stale files in the branch: root `*.log`, 3 unused model files, `results/`, `figures/`, `gifs/`,
   `analysis/`, `goalrescue_j18_to_j20.diff`.
4. A fix for the slow-closure limit (seed 13, episode 1680); it changes flights and needs a new evaluation.
5. Alignment of the heading-text fix with branch `final-sa` (session hail-mary-sa has its own function).
