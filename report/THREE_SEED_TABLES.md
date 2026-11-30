# Three-seed tables (seeds 7 / 11 / 42)

Built with `tools/final_tables.py` (2026-11-29, update 23:55). 1000 episodes per seed, except where the row name says 2000.
- FINAL SA: jobs 211665 (seeds 7 / 11) and 195769 (seed 42).
- FINAL MA (GRAB_s10p6_k15): jobs 213947 / 213948 (seeds 7 / 11, 2000 episodes) and 214336 (seed 42).
- Previous MA final (L5OB_N52_T52): jobs 211666 (seed 7), 211667 (seed 11) and 193942 (seed 42).

Seeds 7 / 11 served the choice; seed 42 is a table seed only.
Rows come from different jobs and nodes. Rows are not paired, so small row differences are not significant.
For paired tests see `GOAL_RESCUE.md`, `SUMMARY.md` and `RESULTS_TABLE.md`.
"±" is the standard deviation of clean % over the seeds. Core shield has no seed-42 run.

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
| Previous SA final (SNga4sgx) | 7 | 88.5 | 100.0 | 0.1250 | 0.0030 | 0.0000 | 1011 |
| Previous SA final (SNga4sgx) | 11 | 90.2 | 100.0 | 0.1100 | 0.0050 | 0.0000 | 1015 |
| Previous SA final (SNga4sgx) | 42 | 88.7 | 100.0 | 0.1290 | 0.0090 | 0.0000 | 1009 |
| **Previous SA final (SNga4sgx)** | mean of 3 | **89.1 ± 0.9** | 100.0 | 0.1213 | 0.0057 | 0.0000 | 1012 |
| FINAL SA shield (SNga4sgx + I1) | 7 | 88.5 | 100.0 | 0.1220 | 0.0050 | 0.0000 | 1011 |
| FINAL SA shield (SNga4sgx + I1) | 11 | 90.1 | 100.0 | 0.1100 | 0.0060 | 0.0000 | 1015 |
| FINAL SA shield (SNga4sgx + I1) | 42 | 88.9 | 100.0 | 0.1270 | 0.0100 | 0.0000 | 1007 |
| **FINAL SA shield (SNga4sgx + I1)** | mean of 3 | **89.2 ± 0.8** | 100.0 | 0.1197 | 0.0070 | 0.0000 | 1011 |

### Multi agent (1000 episodes x 10 aircraft per seed)
| Set | Seed | Clean % | Goal % | Intr | Area | Sector | Time s |
|---|---|---|---|---|---|---|---|
| Policy alone (no shield) | 7 | 96.10 | 99.85 | 0.0248 | 0.0308 | 0.0044 | 951 |
| Policy alone (no shield) | 11 | 96.21 | 99.85 | 0.0190 | 0.0341 | 0.0059 | 950 |
| Policy alone (no shield) | 42 | 96.83 | 99.92 | 0.0170 | 0.0272 | 0.0051 | 943 |
| **Policy alone (no shield)** | mean of 3 | **96.38 ± 0.39** | 99.87 | 0.0203 | 0.0307 | 0.0051 | 948 |
| SAPT 1M, no shield | 7 | 96.79 | 99.82 | 0.0148 | 0.0247 | 0.0070 | 995 |
| SAPT 1M, no shield | 11 | 96.75 | 99.76 | 0.0184 | 0.0244 | 0.0047 | 992 |
| SAPT 1M, no shield | 42 | 96.84 | 99.73 | 0.0164 | 0.0233 | 0.0051 | 988 |
| **SAPT 1M, no shield** | mean of 3 | **96.79 ± 0.05** | 99.77 | 0.0165 | 0.0241 | 0.0056 | 992 |
| SAPT 1M + final shield | 7 | 98.87 | 99.76 | 0.0016 | 0.0094 | 0.0009 | 1007 |
| SAPT 1M + final shield | 11 | 98.90 | 99.77 | 0.0012 | 0.0098 | 0.0006 | 1000 |
| SAPT 1M + final shield | 42 | 99.04 | 99.74 | 0.0016 | 0.0069 | 0.0005 | 996 |
| **SAPT 1M + final shield** | mean of 3 | **98.94 ± 0.09** | 99.76 | 0.0015 | 0.0087 | 0.0007 | 1001 |

SAPT = Shield-Aware Predictive Training (JEPA arm `shtfcf`, see `SUMMARY.md` section 4). Caveat: the "no shield" SAPT rows still have two goal rules active (`mask_area_goal 1`, `mask_goal_slow 1` stored in the model file), so they are not policy-only. Check job 220174 (seed 13): the rules do not change the clean rate, but the area-goal rule lowers the area events (0.0322 -> 0.0225 per flight); see `SUMMARY.md` section 4.

| Previous MA final (g15 + trap rule 2) | 7 | 98.84 | 99.68 | 0.0012 | 0.0097 | 0.0010 | 999 |
| Previous MA final (g15 + trap rule 2) | 11 | 98.94 | 99.84 | 0.0006 | 0.0104 | 0.0003 | 990 |
| Previous MA final (g15 + trap rule 2) | 42 | 99.18 | 99.81 | 0.0010 | 0.0073 | 0.0000 | 985 |
| **Previous MA final (g15 + trap rule 2)** | mean of 3 | **98.99 ± 0.17** | 99.78 | 0.0009 | 0.0091 | 0.0004 | 991 |
| Previous MA final (L5OB_N52_T52) | 7 | 98.92 | 99.83 | 0.0000 | 0.0093 | 0.0018 | 997 |
| Previous MA final (L5OB_N52_T52) | 11 | 99.13 | 99.95 | 0.0000 | 0.0093 | 0.0005 | 987 |
| Previous MA final (L5OB_N52_T52) | 42 | 99.23 | 99.86 | 0.0000 | 0.0075 | 0.0006 | 986 |
| **Previous MA final (L5OB_N52_T52)** | mean of 3 | **99.09 ± 0.16** | 99.88 | 0.0000 | 0.0087 | 0.0010 | 990 |
| FINAL MA shield (GRAB_s10p6_k15; seeds 7/11: 2000 episodes) | 7 | 98.97 | 100.00 | 0.0000 | 0.0121 | 0.0013 | 999 |
| FINAL MA shield (GRAB_s10p6_k15; seeds 7/11: 2000 episodes) | 11 | 99.06 | 100.00 | 0.0000 | 0.0109 | 0.0008 | 996 |
| FINAL MA shield (GRAB_s10p6_k15; seeds 7/11: 2000 episodes) | 42 | 99.27 | 100.00 | 0.0000 | 0.0100 | 0.0006 | 983 |
| **FINAL MA shield (GRAB_s10p6_k15; seeds 7/11: 2000 episodes)** | mean of 3 | **99.10 ± 0.15** | 100.00 | 0.0000 | 0.0110 | 0.0009 | 993 |
