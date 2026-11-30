# MA result note, 2026-11-30: escape-heading check, weaker rescue, speed floor

Author: session "hail-mary" (MA shield). For the report branch.
Status at 03:25: all sections are final. No job of this session runs.

Result in one line: all three levers fail. The MA final line stays `GRAB_s10p6_k15` (snapshot j20). There is no new
line for seed 42.

## 0. Aim and rules

- Aim: beat the third place of the MA board (Natasumushi: clean 99.45 %, goal 99.92 %, intrusions 0, area 0.0064,
  sector 0.0000, time 957 s) on area, sector and time, with 0 intrusions and goal >= 99.93 % on seed 42.
- Start point: MA final line `GRAB_s10p6_k15` (snapshot j20). Seed 42, job 214336: 99.27 / 100.00 / 0 / 0.0100 / 0.0006 / 983 s.
- Tune on seeds 13 / 17. Choose on seeds 7 / 11. Seed 42 is not used for a choice.
- Each job holds the reference and the candidates on one node. Each run has 2000 episodes (20 000 flights).
- A decision uses only the paired differences in one job. The node CPU type changes the flights (see section 6).

Terms:
- Sector exit flight: a flight with one or more sector exit events.
- Cross rule: `--mask-area-goal 2`. When no route plan fits the time budget, the aircraft may cross the areas on the
  straight line to the goal.
- Goal rescue: `--mask-rescue K`. The same crossing when the route is off or the plan fails, and
  time left x ground speed < K x straight goal distance.
- Escape-heading check: `--mask-escape-s T`. A heading is allowed only if the point after T seconds on that heading
  still has an escape heading (a free path of `--mask-dist-km` in some direction of the full circle).
  `--mask-escape-mode 2`: the escape path stays in the sector and out of the areas. Mode 1: sector only.
- Placebo: the final line with one small change (+0.3 on one turn action, one time). It shows the effect of chance.

## 1. Escape-heading check: code and smoke

- Code: `rl_tf/heading_mask.py` (`escape_ok`, `choose_offset_arc`), `rl_tf/envs.py` (`_mask_turn`). Flags off = identity.
- Snapshot j22 = j20 + the check. Snapshot j20 did not change.
- Smoke 214766 (40 episodes, gpu15): j20 and j22 with the final line are equal in 400 of 400 flights.
  All runs exit 0. Non-finite rows 0. Intrusions 0.
- T = 60 s blocks 805 of 39 264 decisions (2.0 %) in mode 2 and 66 of 39 174 (0.17 %) in mode 1.
- Mean flight time: 977 s (mode 2) and 975 s (mode 1) against 976 s.

## 2. Escape-heading check: exact replay on known sector exits

Method: a process fork repeats an episode exactly (control child = first run in all episodes). A child sets the flag
from decision 0 ("whole") or 30 decisions before the sector exit ("lead").

Replay 1 (array job 214641, snapshot j21, mode 2 only): 34 episodes of seeds 13 / 17 with 40 sector exit flights.

| Line | Sector exit flights, whole | Sector exit flights, lead |
|---|---|---|
| Final line | 40 | 40 |
| T = 60 s | 14 | 22 |
| T = 90 s | 17 | 18 |
| T = 120 s | 21 | 21 |

- Area flights: 31 to 38 against 32. Goal misses: 1 to 3 against 3. T = 120 s adds 2 intrusion flights.
- This replay has no placebo. Replay 2 adds it.

Replay 2 (array job 214767, snapshot j22): 28 episodes with 36 sector exit flights.

| Line | Sector exit flights, whole | Sector exit flights, lead |
|---|---|---|
| Final line | 36 | 36 |
| Placebo (2 children) | 26, 25 | 32, 31 |
| Mode 2, T = 60 s | 15 | 24 |
| Mode 2, T = 90 s | 19 | 21 |
| Mode 1, T = 60 s | 21 | 26 |
| Mode 1, T = 90 s | 21 | 18 |

- The episodes are selected because they have an exit. A small change alone removes 28 to 31 % of the exits (whole)
  and 11 to 14 % (lead). This is a selection effect, not a gain.
- The check removes 16 to 42 % more than the placebo. So a part of the effect is real.
- Goal misses: 1 to 4 against 3. Area flights: 34 to 43 against 36.
- Two intrusion flights (one pair) occur in 3 of the 8 escape lines and in 1 of the 4 placebo lines.
- Expected result of the paired runs: a partial decrease of the sector exits, not 0.0000.

## 3. Escape-heading check: paired runs on seeds 13 / 17 (negative result)

Jobs: 214950 (seed 13, gpu28), 214951 (seed 17, gpu30). Snapshot j22. All runs exit 0.
Line names: `E2` = mode 2, `E1` = mode 1, `T60` = `--mask-escape-s 60`. Values: seed 13 // seed 17.

| Line | Intrusion flights | Goal misses | Sector exit flights | Area events | Clean diff, % points | Time, s | Decisions that the check changes |
|---|---|---|---|---|---|---|---|
| `GRAB_s10p6_k15` (reference) | 0 // 0 | 3 // 5 | 22 // 19 | 212 // 280 | 0 | 996.6 // 1001.5 | 0 |
| `K15_E2T30` | 2 // 0 | 7 // 2 | 20 // 14 | 221 // 280 | -0.03 // +0.04 | 997.1 // 1002.3 | 0.18 % // 0.17 % |
| `K15_E2T60` | 4 // 2 | 1 // 3 | 19 // 14 | 184 // 284 | +0.10 // +0.02 | 994.9 // 1003.3 | 2.51 % // 2.51 % |
| `K15_E2T90` | 0 // 2 | 3 // 4 | 18 // 25 | 182 // 259 | +0.13 // +0.01 | 995.1 // 1002.6 | 4.73 % // 4.72 % |
| `K15_E1T60` | 4 // 2 | 2 // 8 | 15 // 18 | 206 // 292 | +0.03 // -0.01 | 996.1 // 1001.9 | 0.38 % // 0.33 % |
| `K15_E1T90` | 4 // 0 | 7 // 3 | 20 // 16 | 217 // 303 | -0.04 // -0.03 | 996.4 // 1002.1 | 1.18 % // 1.11 % |

- Decision rule: intrusion flights not higher, goal misses not higher, sector exit flights clearly lower on the two seeds.
- Intrusions: each line has an intrusion pair on one seed or on the two seeds. The reference has 0 // 0.
  The 10 runs give 10 intrusion pairs in 10 different episode / line cases (seed 13: episodes 464, 1116, 1008, 1125,
  1607, 464, 1927; seed 17: 776, 995, 1827).
- This is more than chance. The escape lines have 10 pairs in 54 142 flights that differ from the reference (1 pair per
  5 400). The speed-floor line `K15_SF10` (section 5) has 1 pair in 35 738 flights that differ.
- Sector: the mean decrease is about 15 % (22 -> 15 to 20; 19 -> 14 to 25). The difference between two lines with no
  rule change for the sector is as large (section 5: 25 // 13 against 22 // 18). So the decrease is not clear.
  The value 0.0000 is far away.
- Area: mode 2 with T = 60 / 90 s decreases the area events on seed 13 by 13 to 14 % (clean +0.10 / +0.13, the 95 %
  interval does not include 0). On seed 17 the change is +1 % / -8 % and the clean difference is not significant.
- Each decision of the check is safe by the separation test of the mask. The intrusions come later in the episode.
  The cause is not examined. A possible cause: the check moves aircraft away from the heading that the other aircraft
  expect (`--mask-intent 2`), and from the heading nearest to the request.
- Conclusion: all five lines fail the first rule (intrusions). No line goes to seeds 7 / 11. The check stays off.
- Leaderboard tool (ranks by clean %, seeds not matched): all lines place 5 of 8 on seed 13 and 6 of 8 on seed 17.

## 4. Weaker goal rescue (negative result)

Jobs: 214737 (seed 13, gpu30), 214739 (seed 17, gpu14). Snapshot j20. All runs exit 0.
Values: seed 13 // seed 17. `p` = `--mask-cross-persist`. `k15` = `--mask-rescue 1.5`.

| Line | Goal misses | Area events | Crossings (of them rescue) | Sector exit flights | Intrusion flights | Clean diff, % points |
|---|---|---|---|---|---|---|
| `GRAB_s10p6_k15` (reference) | 5 // 8 | 215 // 306 | 41 (7) // 56 (14) | 21 // 18 | 2 // 0 | 0 |
| `GRAB_s10p12_k15` | 4 // 8 | 218 // 296 | 40 (8) // 54 (14) | 21 // 17 | 2 // 0 | +0.00 // +0.01 |
| `GRA_s10p12` (no rescue) | 4 // 11 | 209 // 275 | 37 (0) // 44 (0) | 21 // 17 | 2 // 0 | +0.01 // +0.05 |
| `GRA_s10p20` (no rescue) | 7 // 15 | 198 // 268 | 37 (0) // 43 (0) | 21 // 17 | 2 // 0 | +0.02 // +0.05 |

- Pass rule: goal misses at or below about 3 per 10 000 flights, and area clearly lower.
- `GRAB_s10p12_k15`: the area does not change clearly (+1 % // -3 %).
- `GRA_s10p12` and `GRA_s10p20`: the area decreases 3 to 12 %, but the goal misses on seed 17 increase to 11 and 15
  per 20 000 flights. This is above the limit.
- No line passes. The final line stays. There is no 7 / 11 run for this lever alone.

Where the area events of the final line come from (events, seed 13 // seed 17; jobs 214738 / 214740):

| Cause | Area events | Share |
|---|---|---|
| The flight starts inside an area | 66 // 117 | 31 % // 38 % |
| Cross rule and goal rescue | 70 // 104 | 33 % // 34 % |
| Trap fallback goes into an area | 39 // 61 | 18 % // 20 % |
| Other | 37 // 24 | 17 % // 8 % |

- A start inside an area gives an event that no rule can prevent.
- Without the cross rule and the rescue, the goal misses are 32 // 38 per 20 000 flights (99.84 % // 99.81 %, jobs
  211909 / 211910). So the cross events are the price of the goal.
- On seed 42 the area is 0.0068 without the cross rule and 0.0100 with the final line. Each value is above 0.0064.
- Conclusion: area below 0.0064 together with goal >= 99.93 % is not reachable with these rules.

## 5. Speed floor (negative result)

Jobs: 214738 (seed 13, gpu16), 214740 (seed 17, gpu15). Snapshot j20. All runs exit 0.
`--mask-speed-floor F`: the speed action is at least F. Values: seed 13 // seed 17.

| Line | Flights that differ from the reference | Time, s | Goal misses | Sector exit flights | Intrusion flights |
|---|---|---|---|---|---|
| `GRAB_s10p6_k15` (reference) | 0 | 996.6 // 1002.7 | 3 // 8 | 22 // 18 | 0 // 0 |
| `K15_SF00` (F = 0.0) | 0 // 0 | 996.6 // 1002.7 | 3 // 8 | 22 // 18 | 0 // 0 |
| `K15_SF05` (F = 0.5) | 309 // 336 | 996.6 // 1002.5 | 2 // 7 | 20 // 18 | 0 // 0 |
| `K15_SF10` (F = 1.0) | 17 848 // 17 890 | 995.8 // 1002.9 | 4 // 2 | 25 // 13 | 2 // 0 |

- The policy already sends a speed action of 0 or more in all decisions, and of 0.5 or more in almost all.
- Full speed in all decisions changes the mean flight time by -0.8 s // +0.2 s. The gap to the third place is 26 s.
- F = 1.0 adds one intrusion pair on seed 13.
- Conclusion: the speed is not the cause of the time gap. The cause is path length. The lever fails.

## 6. Side findings

- Node effect: the final line `GRAB_s10p6_k15` has 2 intrusion flights (one pair, episode 1680, KL004 / KL009) on
  seed 13 on gpu30 (AMD EPYC 9534, job 214737). The same line has 0 on gpu16 in job 214738. The two lines without the
  rescue in job 214737 have the same pair. So the cause is the base rule set and the node, not the rescue.
  "0 intrusions" is a result of one seed on one node; it is not a guarantee.
- BlueSky prints the traceback `txt2hdg needs either a float` in some logs. It also occurs in runs of the old final
  line, so it does not come from the new rules. The cause is not known (probably a NaN heading command).
- Leaderboard tool (`analysis.leaderboard_compare --offline`, ranks by clean %, seeds not matched): the reference and
  all lines of sections 4 and 5 place 5 of 8 on seed 13 and 6 of 8 on seed 17.
