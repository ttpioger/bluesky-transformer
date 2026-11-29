# SA Hail Mary handoff — BlueSky-Gym single agent (AI4REAL-NET)

Written 2026-11-25 by `claude-daic` for a new Fable session. Deadline of the competition: **2026-11-30**.
Parent document: `tpioger/HAILMARY_HANDOFF.md`. Read its section 2 (rules) and section 6 (do not repeat) first.
This document covers the **single-agent (SA) track only**.

## 1. Mission

Move the SA entry up the leaderboard. Current place on seed 42: **8 of 10** (86.6 % clean).

| Seed 42, SA | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|
| Leaders (4 teams) | 89.2 | 100.0 | 0.116-0.123 | 0.003 | 0.000 | 909-1094 |
| 7th: Moin! | 88.1 | 99.9 | 0.135 | 0.002 | 0.001 | 1015 |
| 6th: ThinkTUWien | 88.6 | 99.7 | 0.123 | 0.004 | 0.000 | 1138 |
| **Ours** (sa_route_ft_final + full shield) | 86.6 | 99.7 | 0.148 | 0.021 | 0.002 | 1016 |

Leaderboard snapshot: `bluesky_mask/bluesky_rl_transformer/results/leaderboard_20261125-0335.json`.
The leaders sit at the floor: an SA flight that starts in a loss of separation (LoS) always fails, and
`intr 0.116` is that floor. Our avoidable gap is about 2.6 points: later LoS (~3 %), area entries (~2 %), goal (0.3 %).

## 2. User decisions that bind you

- **Method:** one method for both tracks: Transformer policy, PPO with Lagrangian costs, the same Safe-RL shield at
  test time. SA is trained in SA. MA is fine-tuned in MA from the SA model (the `hail-mary` session owns MA).
- **Evaluation jobs:** you may submit them without asking (`--gres=none`). **Training needs the user's OK.** Smoke first.
- **Seed-42 table:** a first version is made today (2026-11-25) by `claude-daic`. The final update is due
  **Fri 2026-11-28 evening**. Never choose on seed 42. Tune on 13 / 17 (600 ep), choose on 7 / 11 (1000 ep).
- Prose in ASD-STE100. After each table, the placement line (`analysis.leaderboard_compare`, see parent section 2).

## 3. Ownership

| Session | Owns |
|---|---|
| you (new SA Fable) | SA ideas, SA code in your own worktree, SA evaluations, SA training proposals |
| `hail-mary` (Fable) | MA, JEPA, worktrees `bluesky_ma`, `bluesky_jepa`, snapshots `tpioger/hm/snap/g*` |
| `claude-daic` | shared evaluations, seed-42 table, commits/pushes, videos, organizer message draft |

Do not edit other sessions' worktrees or snapshots. Message `claude-daic` for commits and the seed-42 table.

## 4. Start state (code, models, tools)

- Model: `bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt` (one model; trained in SA).
- Committed final code: branch `final-shield-g15` (local commit `fc33b6e`, worktree `bluesky_final`, push pending).
- SA work code: worktree `/tudelft.net/staff-umbrella/rlml/bluesky_salook` (= `fc33b6e` + look-ahead + recorder
  presets, uncommitted). **Make your own worktree from it** (copy the diff), e.g. `bluesky_sa2`.
  Frozen copies for jobs: `tpioger/hm/snap/daic_sl3` (latest). Jobs never run from a live worktree.
- SA final flags (full shield): `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1
  --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-route-km 3`
- Evaluation: `tpioger/claude_tools/daic_eval.sh` (array; task line `MODEL ENV SEED EPISODES TAG FLAGS`;
  env `HM_W=<snapshot>/bluesky_rl_transformer HM_TASKS=<file> ZP=0|1`). Results in `tpioger/hm/res/results/`.
  Summary with paired 95 % CI: `python claude_tools/hm_sum.py REFTAG TAG... --env sa --seeds 13 17 --eps 600`.
  A 600-episode SA task takes 20-30 min, 1000 episodes about 33 min (16 CPUs).
- Diagnosis: `claude_tools/sa_los_exact.py SEED EPISODES` (replays the exact evaluation, logs the first later LoS of
  each flight; hard-coded to `bluesky_fbt4` and the old result file: copy and adapt the paths).
- Videos: `python -m scripts.record_snapshots --env sa --models M.pt --panels m0 sa_zero sa_final sa_look --seeds S
  --out OUT` (in `bluesky_salook`; panels = RL only, shield only, RL + shield, + look-ahead). The area counter now
  checks 20 points between frames (fixed 2026-11-25).
- References on 13 / 17, 600 ep, look-ahead off: tag `LKref`. On 7 / 11, 1000 ep: tag `REFsafull`.

## 5. What we know about SA (measured)

| Fact | Source |
|---|---|
| Policy-off ablation (shield only): 76.7 / 77.7 vs 85.4 / 87.6 (7 / 11). The SA policy adds about 9 points | jobs 182595/6 |
| ~70 % of later LoS come after a trap (no free heading near the goal bearing); the mask corrects 6-7 times/min; intruders fly straight; warning ~45 s. Cause: greedy minimal-change choice | parent status 2026-11-24 20:40 |
| ~30 % of later LoS happen within 40 s of the start (start distance 9.6-14 km): almost unavoidable | same |
| Two-step look-ahead (`--mask-look-s 60 --mask-look-km 25 --mask-look-deg 180`): 13 / 17 +1.67 (sig) / +0.50; 7 / 11 +0.40 / +0.30 (n.s.). `--mask-look-s 30 --mask-look-km 25`: 13 / 17 +1.17 (sig) / +0.83; 7 / 11 pending (job 182721) | 2026-11-25 |
| Look-ahead in MA (g15): no gain (-0.17 .. +0.10) -> SA only | job 182721 |
| Area entry example SA seed 25: track clips the tip of an area for 1 s; the shield uses margin 0 in SA (MA uses 0.5 km). Margin test 0.3 / 0.5 / 0.5 + look: job 182846 (tags MG03, MG05, MG05LK30) | 2026-11-25 |
| `--mask-pref-nm 7 --mask-pref-req 1` (MA intrusion fix): SA -1.0 / -1.33, +60 s -> not for SA | parent |
| Speed floor 1.0, near-aircraft rule, right-hand rule, safety critic, planner: no gain in SA | parent section 6 |
| Longer / denser SA fine-tunes (sa_route_ft2, sa_dense), safety-map input (sa_smap): worse on 7 / 11 | parent section 6 |
| Leaders fly 909-1014 s; we fly ~1016-1027 s | leaderboard |

## 6. Suggested plan (your call)

1. Read the results of jobs 182721 and 182846 (`hm_sum.py`, tags above). Fix the SA set candidate.
2. Exact failure breakdown of the candidate on 13 / 17 (adapt `sa_los_exact.py`): start LoS, later LoS after a trap,
   later LoS without a trap, area clip (< 0.5 km deep), deep area entry, goal missed, sector exit. Target the largest
   avoidable class.
3. Ideas not yet tested: speed choices inside the look-ahead; look-ahead only near traffic; a sector-edge margin;
   choice among safe headings by time-to-goal instead of minimal change.
4. A training idea needs the user's OK and must beat `sa_route_ft_final` on 7 / 11 with the shield (Tier C),
   and not lose Tier A. Three SA fine-tunes already got worse (parent section 6).
5. Send the candidate set to `claude-daic` for the seed-42 table (today's version and the Friday update).

## 7. Start prompt for the new session

> Read `/tudelft.net/staff-umbrella/rlml/tpioger/SA_HAILMARY_HANDOFF.md`, then sections 2 and 6 of
> `HAILMARY_HANDOFF.md` and `~/.claude/CLAUDE.md`. You own the single-agent track. Goal: the best SA clean % on seeds
> 7 / 11 under the rules, for the seed-42 table on Fri 2026-11-28. Evaluation jobs are pre-approved; training needs
> my OK. Coordinate with the sessions `claude-daic` (evals, table, git) and `hail-mary` (MA).
