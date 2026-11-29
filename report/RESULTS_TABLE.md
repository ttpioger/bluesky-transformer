# Seed-42 results vs leaderboard (snapshot results/leaderboard_20261125-0335.json, unofficial, self-reported)
Model for both tracks: sa_route_ft_final (trained in SA only; MA is zero-shot). 1000 episodes (MA x 10 aircraft).

## Single agent
| # | Team | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| 1 | somnathab3 | 89.2 | 100.0 | 0.116 | 0.003 | 0.000 | 909 |
| 2 | TEAM ROBIN | 89.2 | 100.0 | 0.116 | 0.003 | 0.000 | 913 |
| 3 | Natasumushi | 89.2 | 100.0 | 0.119 | 0.003 | 0.000 | 1014 |
| 4 | Smart | 89.2 | 100.0 | 0.123 | 0.003 | 0.000 | 1094 |
| 5 | IASL | 88.9 | 99.9 | 0.127 | 0.003 | 0.000 | 1026 |
| 6 | OURS final SA shield (SNga4sgx) | 88.7 | 100.0 | 0.129 | 0.009 | 0.000 | 1009 |
| 7 | ThinkTUWien | 88.6 | 99.7 | 0.123 | 0.004 | 0.000 | 1138 |
| 8 | Moin! | 88.1 | 99.9 | 0.135 | 0.002 | 0.001 | 1015 |
| 9 | solomon | 79.3 | 96.1 | 0.211 | 0.044 | 0.000 | 1265 |
| 10 | yojul | 48.4 | 89.8 | 0.551 | 0.134 | 0.043 | 1762 |
OURS: would place 6 of 10 (gap to 5th: 0.2 pt; gap to 3rd: 0.5 pt). Job 185961, 2026-11-26 03:00.
Replaced row (LK30k25): 87.1 / 99.6 / 0.144 / 0.014 / 0.000 / 1020 (8 of 10).
Choice of SNga4sgx on seeds 7 / 11 (1000 ep, same node vs SNlk): 88.50 / 90.20, +2.20 / +2.10. Seed 42 was not used for the choice.
Shield corrections on seed 42: 9.5 % of decisions; 186 all-blocked fallbacks.
Final SA flag set: see shield rules page (snapshot hm/snap/sa2_f7). Updated 2026-11-26 03:05; final update due Fri 2026-11-28.

## Multi agent
| # | Team | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| 1 | TEAM ROBIN | 99.55 | 100.00 | 0.0000 | 0.0056 | 0.0000 | 888 |
| 2 | somnathab3 | 99.55 | 100.00 | 0.0000 | 0.0065 | 0.0000 | 946 |
| 3 | Natasumushi | 99.38 | 99.88 | 0.0000 | 0.0067 | 0.0000 | 952 |
| 4 | IASL | 99.34 | 99.68 | 0.0008 | 0.0039 | 0.0000 | 980 |
| 5 | OURS g15 + trap rule 2 at 4 NM (final MA) | 99.18 | 99.81 | 0.0010 | 0.0073 | 0.0000 | 985 |
| 6 | ThinkTUWien | 99.02 | 99.47 | 0.0024 | 0.0037 | 0.0000 | 1002 |
| 7 | Smart | 98.11 | 98.86 | 0.0060 | 0.0051 | 0.0001 | 1107 |
| 8 | solomon | 93.67 | 98.04 | 0.0178 | 0.0527 | 0.0001 | 1025 |
Ours before the Hail Mary (full shield): 97.97 / 99.34 / 0.0104 / 0.0147 / 0.0006 / 985 (6 of 8 on this board).
Replaced row g9: 99.08 / 99.80 / 0.0022 / 0.0075 / 0.0001 / 984.
Replaced row g15 (no trap rule): 99.04 / 99.79 / 0.0020 / 0.0076 / 0.0003 / 987.
MA final chosen on 7 / 11 (2026-11-26 00:50): + `--mask-trap-rules 2 --mask-trap-los-nm 4`, snapshot jepa/snap/j10. Seed-42 job 185919 (same node). Leaderboard snapshot 2026-11-25 19:42: Natasumushi now 99.45 (3rd).
JEPA fine-tune shtfcf 1M + same shield: 99.04 / 99.74 / 0.0016 / 0.0069 / 0.0005 / 996 (5 of 8). Without shield: SA zero-shot 96.83, shtfcf 1M 96.84 (both 7 of 8).
OURS: would place 5 of 8.

## Report tables: three seeds (7, 11, 42), 1000 episodes each (added 2026-11-26 11:50)
Mean ± sample std over seeds. Seed 42 is the leaderboard seed; 7/11 were used for choices. Rows come from different jobs/nodes (node noise about ±0.2 pt MA). Script: tpioger/claude_tools/final_tables.py. SA policy alone: job 187461 (--heading-mask 0).

### Single agent (1000 episodes per seed)
| Set | Seed | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| Policy alone (no shield) | 7 | 83.5 | 99.9 | 0.1950 | 0.0350 | 0.0030 | 995 |
| Policy alone (no shield) | 11 | 85.4 | 99.9 | 0.1660 | 0.0260 | 0.0030 | 992 |
| Policy alone (no shield) | 42 | 84.9 | 99.9 | 0.1790 | 0.0260 | 0.0000 | 978 |
| **Policy alone (no shield)** | mean of 3 | **84.6 ± 1.0** | 99.9 | 0.1800 | 0.0290 | 0.0020 | 988 |
| Core shield (REFsafull) | 7 | 85.4 | 99.7 | 0.1720 | 0.0130 | 0.0000 | 1027 |
| Core shield (REFsafull) | 11 | 87.6 | 99.9 | 0.1420 | 0.0130 | 0.0010 | 1017 |
| Core shield (REFsafull) | 42 | missing |||||| 
| **Core shield (REFsafull)** | mean of 2 | **86.5 ± 1.6** | 99.8 | 0.1570 | 0.0130 | 0.0005 | 1022 |
| Core + look-ahead (LK30k25) | 7 | 86.1 | 99.7 | 0.1560 | 0.0090 | 0.0000 | 1026 |
| Core + look-ahead (LK30k25) | 11 | 88.2 | 99.6 | 0.1330 | 0.0060 | 0.0000 | 1022 |
| Core + look-ahead (LK30k25) | 42 | 87.1 | 99.6 | 0.1440 | 0.0140 | 0.0000 | 1020 |
| **Core + look-ahead (LK30k25)** | mean of 3 | **87.1 ± 1.1** | 99.6 | 0.1443 | 0.0097 | 0.0000 | 1023 |
| FINAL SA shield (SNga4sgx) | 7 | 88.5 | 100.0 | 0.1250 | 0.0030 | 0.0000 | 1011 |
| FINAL SA shield (SNga4sgx) | 11 | 90.2 | 100.0 | 0.1100 | 0.0050 | 0.0000 | 1015 |
| FINAL SA shield (SNga4sgx) | 42 | 88.7 | 100.0 | 0.1290 | 0.0090 | 0.0000 | 1009 |
| **FINAL SA shield (SNga4sgx)** | mean of 3 | **89.1 ± 0.9** | 100.0 | 0.1213 | 0.0057 | 0.0000 | 1012 |

### Multi agent (1000 episodes x 10 aircraft per seed)
| Set | Seed | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| Policy alone (no shield) | 7 | 96.10 | 99.85 | 0.0248 | 0.0308 | 0.0044 | 951 |
| Policy alone (no shield) | 11 | 96.21 | 99.85 | 0.0190 | 0.0341 | 0.0059 | 950 |
| Policy alone (no shield) | 42 | 96.83 | 99.92 | 0.0170 | 0.0272 | 0.0051 | 943 |
| **Policy alone (no shield)** | mean of 3 | **96.38 ± 0.39** | 99.87 | 0.0203 | 0.0307 | 0.0051 | 948 |
| JEPA shtfcf 1M, no shield | 7 | 96.79 | 99.82 | 0.0148 | 0.0247 | 0.0070 | 995 |
| JEPA shtfcf 1M, no shield | 11 | 96.75 | 99.76 | 0.0184 | 0.0244 | 0.0047 | 992 |
| JEPA shtfcf 1M, no shield | 42 | 96.84 | 99.73 | 0.0164 | 0.0233 | 0.0051 | 988 |
| **JEPA shtfcf 1M, no shield** | mean of 3 | **96.79 ± 0.05** | 99.77 | 0.0165 | 0.0241 | 0.0056 | 992 |
| JEPA shtfcf 1M + final shield | 7 | 98.87 | 99.76 | 0.0016 | 0.0094 | 0.0009 | 1007 |
| JEPA shtfcf 1M + final shield | 11 | 98.90 | 99.77 | 0.0012 | 0.0098 | 0.0006 | 1000 |
| JEPA shtfcf 1M + final shield | 42 | 99.04 | 99.74 | 0.0016 | 0.0069 | 0.0005 | 996 |
| **JEPA shtfcf 1M + final shield** | mean of 3 | **98.94 ± 0.09** | 99.76 | 0.0015 | 0.0087 | 0.0007 | 1001 |
| FINAL MA shield (g15 + trap rule 2) | 7 | 98.84 | 99.68 | 0.0012 | 0.0097 | 0.0010 | 999 |
| FINAL MA shield (g15 + trap rule 2) | 11 | 98.94 | 99.84 | 0.0006 | 0.0104 | 0.0003 | 990 |
| FINAL MA shield (g15 + trap rule 2) | 42 | 99.18 | 99.81 | 0.0010 | 0.0073 | 0.0000 | 985 |
| **FINAL MA shield (g15 + trap rule 2)** | mean of 3 | **98.99 ± 0.17** | 99.78 | 0.0009 | 0.0091 | 0.0004 | 991 |

## Final SA shield: seeds 7 / 11 (choice seeds, 1000 episodes each; added 2026-11-26 12:05)
| Set | Seed | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| Policy alone (NOSH) | 7 | 83.5 | 99.9 | 0.195 | 0.035 | 0.003 | 995 |
| Core shield (REFsafull) | 7 | 85.4 | 99.7 | 0.172 | 0.013 | 0.000 | 1027 |
| Core + look-ahead (LK30k25) | 7 | 86.1 | 99.7 | 0.156 | 0.009 | 0.000 | 1026 |
| SNlk | 7 | 86.3 | 99.8 | 0.156 | 0.007 | 0.000 | 1023 |
| FINAL SA shield (SNga4sgx) | 7 | 88.5 | 100.0 | 0.125 | 0.003 | 0.000 | 1011 |
| Policy alone (NOSH) | 11 | 85.4 | 99.9 | 0.166 | 0.026 | 0.003 | 992 |
| Core shield (REFsafull) | 11 | 87.6 | 99.9 | 0.142 | 0.013 | 0.001 | 1017 |
| Core + look-ahead (LK30k25) | 11 | 88.2 | 99.6 | 0.133 | 0.006 | 0.000 | 1022 |
| SNlk | 11 | 88.1 | 99.6 | 0.134 | 0.006 | 0.000 | 1023 |
| FINAL SA shield (SNga4sgx) | 11 | 90.2 | 100.0 | 0.110 | 0.005 | 0.000 | 1015 |
Seed 42 SA policy alone (NOSH, job 187461): 84.9 / 99.9 / 0.179 / 0.026 / 0.000 / 978 -> would place 8 of 10.

## MA final candidate, seed 42 (job 193942, gpu35, 2026-11-27 04:20, snapshot jepa/snap/j17, paired on one node)
| set | clean % | goal % | intr | area | sector | time s | intr flights | placement |
|---|---|---|---|---|---|---|---|---|
| F_SAref (old final set) | 99.24 | 99.88 | 0.0010 | 0.0076 | 0.0000 | 986 | 10 | 5 of 8 |
| L5OB_N52_T52 (new final set) | 99.23 | 99.86 | 0.0000 | 0.0075 | 0.0006 | 986 | 0 | 5 of 8 |
Clean diff -0.01 [-0.12, +0.10] (ns). Choice made on seeds 7/11 before this run.

## SA seed 42, reference vs I1 (job 195769, gpu35, 2026-11-27 13:46, snapshot hm/snap/sa2_f15, paired on one node)
| set | clean % | goal % | intr | area | sector | time s | placement |
|---|---|---|---|---|---|---|---|
| G0ref (= SNga4sgx flags) | 88.9 | 100.0 | 0.128 | 0.008 | 0.000 | 1009 | 5 of 10 |
| G1x (SNga4sgx + --mask-trap-rules 6 --mask-trap-los-nm 5.2) | 88.9 | 100.0 | 0.127 | 0.010 | 0.000 | 1007 | 5 of 10 |
Not a choice run: the choice is on 7 / 11 (job 195772). SNga4sgx gave 88.7 on another node earlier (node effect).

## SA choice G0ref vs G1x on seeds 7 / 11 x2000 (job 195772, gpu12 / gpu16, paired per seed)
| set | later events | d later [95 % CI] | clean % | goal % | area | sector | time |
|---|---|---|---|---|---|---|---|
| G0ref (SNga4sgx) | 82 | - | 88.83 | 99.97 | 23 | 0 | 1017 |
| G1x | 76 | -6 [-12.2, +0.2], 4 fewer / 0 more flights | 88.80 (-0.03 ns) | 99.97 | 27 | 0 | 1017 |
Per seed: s7 -4, s11 -2. Fresh seeds (193789, 7 seeds): -35 [-48.7, -21.3]. Decision 2026-11-27: SA final = G1x (rank intr > goal > sector > clean).
