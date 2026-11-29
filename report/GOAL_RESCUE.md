# Goal rescue (MA), 2026-11-29

Problem: the MA final L5OB_N52_T52 has 0 intrusions, but goal is not 100 % (about 15-38 goal misses per 20 000 flights).
The top three on the board have 0 intrusions and goal 100 / 100 / 99.92 %.

Variants (all on top of L5OB_N52_T52):
- A, existing code: `--mask-area-goal 2 --mask-cross-share S --mask-cross-persist N`. The shield lets a flight cross an area toward the goal. GRA_s10p6 = S 1.0, N 6. GRA_s09p6 = S 0.9, N 6.
- B, new code (snapshot j20, `--mask-rescue K`): cross an area when the route is off or no plan exists. GRB_k15 = K 1.5, GRB_k20 = K 2.0.
- A + B: GRAB_s10p6_k15 and GRAB_s10p6_k20.
With the new flags off, j20 gives the same flights as j17 (1000 / 1000 flights, smoke jobs 211801 / 211855).

Decision rule (set before the runs): intrusion flights not higher, and goal misses clearly lower on both seeds.
Steps: tuning seeds 13 / 17, then choice seeds 7 / 11, then seed 42 for the table only.
The choice (GRAB_s10p6_k15, fallback GRA_s10p6) was written down before the seed-42 run (`agent_notes/s42_gr_PREREG.txt`).
Each table comes from one job on one node, so lines inside a table are paired.
Goal misses = flights that do not reach the goal (from goal % and the flight count).

Paired clean difference against L5OB_N52_T52 [95 % CI] (hail-mary paired analysis):
| Line | Seed 13 | Seed 17 | Seed 7 | Seed 11 |
|---|---|---|---|---|
| GRA_s10p6 | -0.03 [-0.07, +0.01] | -0.03 [-0.06, -0.01] | -0.03 [-0.05, -0.00] | -0.01 [-0.03, +0.01] |
| GRA_s09p6 | -0.10 (sig) | -0.10 (sig) | | |
| GRB_k15 | -0.03 | -0.03 | | |
| GRB_k20 | -0.05 (sig) | -0.04 (sig) | | |
| GRAB_s10p6_k15 | | | -0.04 [-0.07, -0.02] | -0.02 [-0.04, +0.00] |
| GRAB_s10p6_k20 | -0.07 (sig) | -0.08 (sig) | -0.06 [-0.09, -0.02] | -0.04 [-0.07, -0.01] |

Reading:
- Intrusions stay 0 in all lines and on all seeds. Sector exits do not change.
- Goal misses fall from 31-38 to 1-8 per 20 000 flights (A), and to 1-4 (A + B).
- The cost is more area entries (+0.002 to +0.004 per flight) and a small clean loss (0.01-0.08; GRA_s09p6 0.10).
- B alone helps little (misses -6 to -17). B helps most on top of A.
- K 1.5 did not run on 13 / 17; K 2.0 did. The gap between GRA_s10p6 and GRAB_s10p6_k15 on 7 / 11 is 3 goal misses in 40 000 flights.

## Tables (built with `tools/gr_tables.py`; numbers also in `data/goal_rescue.csv`)

#### Seed 13, 2000 episodes x 10 aircraft, job 211909 (paired, one node)
| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| L5OB_N52_T52 | 99.17 | 99.84 | 32 | 0.0000 | 0.0073 | 0.0011 | 998 |
| GRA_s10p6 | 99.14 | 99.96 | 8 | 0.0000 | 0.0101 | 0.0011 | 997 |
| GRA_s09p6 | 99.08 | 99.97 | 7 | 0.0000 | 0.0120 | 0.0011 | 995 |
| GRB_k15 | 99.14 | 99.87 | 26 | 0.0000 | 0.0086 | 0.0011 | 998 |
| GRB_k20 | 99.12 | 99.89 | 23 | 0.0000 | 0.0093 | 0.0011 | 998 |
| GRAB_s10p6_k20 | 99.10 | 99.99 | 2 | 0.0000 | 0.0114 | 0.0011 | 996 |

#### Seed 17, 2000 episodes x 10 aircraft, job 211910 (paired, one node)
| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| L5OB_N52_T52 | 99.03 | 99.81 | 38 | 0.0000 | 0.0099 | 0.0009 | 1004 |
| GRA_s10p6 | 99.00 | 99.97 | 6 | 0.0000 | 0.0132 | 0.0009 | 1002 |
| GRA_s09p6 | 98.94 | 99.98 | 3 | 0.0000 | 0.0147 | 0.0010 | 1000 |
| GRB_k15 | 99.01 | 99.86 | 29 | 0.0000 | 0.0120 | 0.0010 | 1004 |
| GRB_k20 | 98.99 | 99.89 | 21 | 0.0000 | 0.0132 | 0.0009 | 1003 |
| GRAB_s10p6_k20 | 98.95 | 99.98 | 4 | 0.0000 | 0.0144 | 0.0009 | 1001 |

#### Seed 7, 2000 episodes x 10 aircraft, job 213947 (paired, one node)
| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| L5OB_N52_T52 | 99.02 | 99.84 | 31 | 0.0000 | 0.0086 | 0.0013 | 1000 |
| GRA_s10p6 | 99.00 | 100.00 | 1 | 0.0000 | 0.0118 | 0.0013 | 999 |
| GRAB_s10p6_k15 | 98.97 | 100.00 | 1 | 0.0000 | 0.0121 | 0.0013 | 999 |
| GRAB_s10p6_k20 | 98.97 | 99.99 | 2 | 0.0000 | 0.0124 | 0.0013 | 999 |

#### Seed 11, 2000 episodes x 10 aircraft, job 213948 (paired, one node)
| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| L5OB_N52_T52 | 99.08 | 99.89 | 22 | 0.0000 | 0.0089 | 0.0008 | 998 |
| GRA_s10p6 | 99.08 | 99.98 | 4 | 0.0000 | 0.0103 | 0.0008 | 997 |
| GRAB_s10p6_k15 | 99.06 | 100.00 | 1 | 0.0000 | 0.0109 | 0.0008 | 996 |
| GRAB_s10p6_k20 | 99.05 | 100.00 | 1 | 0.0000 | 0.0114 | 0.0008 | 996 |

#### Seed 42, 1000 episodes x 10 aircraft, job 214336 (paired, one node)
| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| L5OB_N52_T52 | 99.27 | 99.85 | 15 | 0.0000 | 0.0068 | 0.0007 | 985 |
| GRA_s10p6 | 99.28 | 100.00 | 0 | 0.0000 | 0.0098 | 0.0006 | 983 |
| GRAB_s10p6_k15 | 99.27 | 100.00 | 0 | 0.0000 | 0.0100 | 0.0006 | 983 |
