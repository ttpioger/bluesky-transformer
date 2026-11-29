# Leaderboard placement (unofficial board, snapshot 2026-11-29 23:34)

Source: `data/leaderboard_20261129-2334.json` (self-reported values, seed 42, 1000 episodes; judges also weigh novelty and report quality).
Our rows: SA final (job 195769), MA final GRAB_s10p6_k15 (job 214336). Nothing was submitted to the board.

## Ranking 1: by clean % (the board order)
- SA: 5 of 10.
- MA: 5 of 8.

## Ranking 2: user rank order (intrusions, then goal 100 %, then sector exits 0, then clean, area, time)
| Track | Place | Rows above us | Why |
|---|---|---|---|
| SA | 6 of 10 | somnathab3, TEAM ROBIN (0.116), Natasumushi (0.119), Smart, ThinkTUWien (0.123) | our intr 0.127; we are above IASL (same intr, goal 99.9) |
| MA | 3 of 8 | somnathab3, TEAM ROBIN | 0 intr and goal 100.00 like them; our sector 0.0006 against 0.0000. We are above Natasumushi (goal 99.92) |

Previous MA final (L5OB_N52_T52, goal 99.86 on seed 42) was 4 of 8 in ranking 2.

## Board tables (tool output)

**Single agent (leaderboard: seed 42, 1000 episodes)**

| # | Team / run | Clean % | Goal % | Intr | Area | Sector | Time s | Gap to 3rd | Of max | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | somnathab3 | 89.2 | 100.0 | 0.1160 | 0.0030 | 0.0000 | 909 |  |  |  |
| 2 | TEAM ROBIN | 89.2 | 100.0 | 0.1160 | 0.0030 | 0.0000 | 913 |  |  |  |
| 3 | Natasumushi | 89.2 | 100.0 | 0.1190 | 0.0030 | 0.0000 | 1014 |  |  |  |
| 4 | Smart | 89.2 | 100.0 | 0.1230 | 0.0030 | 0.0000 | 1094 |  |  |  |
| 5 | **OURS s42ke1000_sa_route_ft_final_S42G1x** | 88.9 | 100.0 | 0.1270 | 0.0100 | 0.0000 | 1007 | +0.30 | 98.3 % | seed 42, n 1000 |
| 6 | IASL | 88.9 | 99.9 | 0.1270 | 0.0030 | 0.0000 | 1026 |  |  |  |
| 7 | ThinkTUWien<br><small>SAC policy + symbolic safety layer (deployment only)</small> | 88.6 | 99.7 | 0.1230 | 0.0040 | 0.0000 | 1138 |  |  |  |
| 8 | Moin! | 88.1 | 99.9 | 0.1350 | 0.0020 | 0.0010 | 1015 |  |  |  |
| 9 | solomon00003 | 87.2 | 100.0 | 0.1460 | 0.0030 | 0.0000 | 971 |  |  |  |
| 10 | yojul | 48.4 | 89.8 | 0.5510 | 0.1340 | 0.0430 | 1762 |  |  |  |

OURS s42ke1000_sa_route_ft_final_S42G1x: would place 5 of 10

**Multi agent (leaderboard: seed 42, 1000 episodes)**

| # | Team / run | Clean % | Goal % | Intr | Area | Sector | Time s | Gap to 3rd | Of max | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | somnathab3 | 99.55 | 100.00 | 0.0000 | 0.0056 | 0.0000 | 887 |  |  |  |
| 2 | TEAM ROBIN | 99.55 | 100.00 | 0.0000 | 0.0056 | 0.0000 | 888 |  |  |  |
| 3 | Natasumushi | 99.45 | 99.92 | 0.0000 | 0.0064 | 0.0000 | 957 |  |  |  |
| 4 | IASL | 99.34 | 99.68 | 0.0008 | 0.0039 | 0.0000 | 980 |  |  |  |
| 5 | **OURS s42mae1000_GRAB_s10p6_k15_n214336** | 99.27 | 100.00 | 0.0000 | 0.0100 | 0.0006 | 983 | +0.18 | 99.7 % | seed 42, n 10000 |
| 6 | solomon00003 | 99.20 | 99.96 | 0.0028 | 0.0079 | 0.0000 | 905 |  |  |  |
| 7 | ThinkTUWien<br><small>SAC policy + symbolic safety layer (deployment only)</small> | 99.02 | 99.47 | 0.0024 | 0.0037 | 0.0000 | 1002 |  |  |  |
| 8 | Smart | 98.11 | 98.86 | 0.0060 | 0.0051 | 0.0001 | 1107 |  |  |  |

OURS s42mae1000_GRAB_s10p6_k15_n214336: would place 5 of 8

