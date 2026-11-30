# Report summary: final designs, results and studies (2026-11-29, update 23:55)

This file collects the results for the report. All numbers come from job outputs (job IDs given).
Seed rules: tuning on seeds 13 / 17 (and 101-109 for SA), choice on seeds 7 / 11, seed 42 for the table only,
fresh seeds (19 / 23 / 29 / 31, 211-251) for data and confirmation. Seed 42 never served a choice.
Only paired differences inside one job (one node) count: the CPU type changes event counts more than some rules do.

Branches:
- `final-sa`: code of the SA final design (`FINAL_SA.md` holds the flag line).
- `final-ma`: code of the MA final design only (2026-11-30: bugs fixed, study code removed; the final values are the flag defaults; see section 9).
- `report` (this branch): `report/` only, all tables and results. `report-material` is the older copy.

## 1. Final designs

Policy (both tracks): `models/sa_route_ft_final.pt`. Reward: los preset, heading cost -0.05, c2 margin costs
(-0.02, CPA 7.5 NM / 120 s, zone 10 km), CaT -100, replay 0.3, reward scale 0.05. No Lagrangian method.
The MA track uses the SA model with no MA training.

| Track | Shield set | Seed 42: clean % / goal % / intr / area / sector / time s | Placement (unofficial board) |
|---|---|---|---|
| SA | SNga4sgx + I1 (`--mask-trap-rules 6 --mask-trap-los-nm 5.2`) | 88.9 / 100.0 / 0.127 / 0.010 / 0.000 / 1007 (job 195769) | 5 of 10 |
| MA | GRAB_s10p6_k15 = L5OB_N52_T52 + goal rescue (`--mask-area-goal 2 --mask-cross-share 1.0 --mask-cross-persist 6 --mask-rescue 1.5`) | 99.27 / 100.00 / 0.0000 / 0.0100 / 0.0006 / 983 (job 214336) | 5 of 8 |

Choice rank set by the user: intrusions > goal 100 % > sector exits 0 > clean > area > time.
Under this rank: SA 6 of 10, MA 3 of 8 (see `LEADERBOARD.md`).
Previous MA final L5OB_N52_T52 (seed 42, job 193942): 99.23 / 99.86 / 0.0000 / 0.0075 / 0.0006 / 986; same job as 214336: 99.27 / 99.85 / 0.0000 / 0.0068 / 0.0007 / 985.

## 2. MA: path to 0 intrusions

Intrusion flights (sum of two seeds, 20 000 flights per seed and line, paired per job):

| Step | Seeds 13 / 17 | Seeds 7 / 11 |
|---|---|---|
| Previous final set | 56 (jobs 191882/3) | 43 (192734/5) |
| + trap fallback distance L5 + orbit breaker OB6GSD_c30 (L5OB) | 30 | 24 |
| + near-traffic floor 5.2 / 5.03 NM (N52) | 14 | 8 |
| + trap distance 5.2 NM (T52) | 0 (191961/2) | 2 (194284/5, gpu35) / 0 (192734/5, gpu25) |

Seeds 7 / 11 (192734 / 192735), final vs previous final: intr flights -0.85 and -1.30 per 1000 (both significant),
clean +0.07 (ns) and +0.15 (sig), goal misses 54 against 88.

Root cause (hindsight test, exact fork, 0 mismatch in 4000 episodes; seeds 13 / 17, 40 000 flights, candidate L5OB):
- Intrusions: 9 pairs, all grazes (4.75-5.05 NM), all avoidable with a heading the shield saw as free 20-40 s before.
  - Class A (7): blind band. The traffic mask leaves out aircraft already nearer than 5.5 NM, and the set had no near rule.
  - Class B (2): trap fallback accepted a predicted 5.00 NM with no margin (real 4.99 / 4.95 NM).
  - Speed changes of the other aircraft explain 0 of 9. So no intent-conditioned model is needed.
- Sector exits: 35, all avoidable (31 with a free heading), all while the shield is trapped.
- Area flights: 251; 141 from the start geometry (unavoidable); 84 avoidable.
- Goal misses: 70; route levels 6 + hysteresis reach 48, but only 25 with no new event.

Rejected MA options (paired, seeds 7 / 11 unless noted):
| Option | Result | Reason |
|---|---|---|
| NX (trap never leaves sector) | sector flights about 18 -> 0; intr +0.10 / +0.40 per 1000 (sig on 11) | adds intrusions |
| NX2 (sector exit ranked between area entry and LoS) | intr equal; sector flights 18 -> 8, 16 -> 12; area +19 / +17; clean -0.05 / -0.06 (both sig); goal 33 vs 32 | swaps exits into area entries; clean loss |
| RL6 (route levels 6) | goal misses 128 -> 107 over 4 seeds; sector flights 74 -> 124; clean -0.06 / -0.10 (sig on 11) | each goal costs more than 2 sector exits |
| RL6 + hysteresis | similar, clean -0.11 / -0.10 (sig) | as above |
| Sector rules with L5 only (13 / 17) | sector -70-85 %; intr +12 flights on 17 (sig) | adds intrusions |
| P3, larger margins / horizon | more intrusions | rejected earlier |

Last step: + goal rescue (GRAB_s10p6_k15) = FINAL. Intrusion flights stay 0 on 13 / 17 / 7 / 11 / 42; goal misses fall from 22-38 to 1-8 per 20 000 flights. See `GOAL_RESCUE.md`.

Remaining gap to the top two (seed 42): sector exits (0.0006 against 0.0000) and area entries (0.0100 against 0.0056).
Each remaining trap choice is a trade (area entry, sector exit or LoS); a gain needs fewer traps (a cause 80 s or more earlier).

## 3. SA: final choice

I1 = in a trap, take an area entry with separation before a predicted LoS, and never leave the sector.
Later intrusion events (after the start), paired against SNga4sgx:

| Seeds | Flights | Change | Flights better / worse | Goal | Sector | Clean | Area |
|---|---|---|---|---|---|---|---|
| Tuning (13, 17, 101-109) | 5200 | -7 [-12.2, -1.8] | 7 / 0 | equal (same 3 misses) | 0 | 88.15 -> 88.10 | 30 -> 43 |
| Choice 7 / 11 (195772) | 4000 | -6 [-12.2, +0.2] | 4 / 0 | 99.97 both | 0 both | -0.03 ns | 23 -> 27 |
| 8 fresh seeds (193789, 195370) | 16000 | -38 [-52.1, -23.9] | 33 / 0 | 99.86 -> 99.87 | 2 -> 1 | -0.02 ns | 80 -> 121 |
| Seed 42 (table, 195769) | 1000 | intr 0.128 -> 0.127 per flight | | 100.0 both | 0 both | 88.9 both | 0.008 -> 0.010 |

Rejected SA options: P2 (`--mask-near-max 1`) causes a new goal miss (replay 193734: seed 11 flights 354, 1740, 1966);
P7 alone does nothing; P2 + P7 tuning gain (-8) did not transfer; progress tie-break (more intrusions on 4 seeds);
P4 (needs other aircraft routes from the simulator); horizon 150 (no gain).
Caveat: seed 251 flight 730 leaves the sector in both sets, so sector is not 0.0000 on every seed.

## 4. JEPA study (report only; not in the final designs)

| Arm | What | Result |
|---|---|---|
| H2 | multi-step violation heads, shadow shield | heads learn the risk of the state, not of the heading |
| H3(d) | tie-break among allowed headings | no gain |
| H3(a-c) | reduced rules + learned search | the removed rules are worth +1.4-1.8 clean; search wins nothing back (91-93 % "all blocked") |
| H2s (MA) | split: shield acts, JEPA learns residual cost + progress; hard-start training | better policy WITHOUT shield (intr flights -44 % / -15 %, goal misses 9-10 -> 1-2, clean +0.37 / +0.23); under the full shield the gain is gone (jobs 190423/4) |
| H2s tie-breaks | violation / progress head as tie-break | level or significantly worse |
| SA-H2s | split for SA + turn head | policy level; heads do not react to the heading |
| SA progress tie-break | fixes circling flights | goal misses 3 -> 1 but later intrusions +6 / +11 on all seeds |

Branching data (190152-190155, fresh seeds 19 / 23 / 29 / 31, final MA set): 18 969 branch points, 360 411 children
(19 forced headings, held 3 decisions, then 12 decisions with policy + shield):

| Heading | Children | LoS | Area entry | Sector exit | Trap |
|---|---|---|---|---|---|
| shield allows | 228 803 | 342 (0.15 %) | 953 (0.42 %) | 148 (0.06 %) | 3 996 (1.75 %) |
| shield blocks | 131 608 | 3 513 (2.67 %) | 15 501 (11.78 %) | 2 550 (1.94 %) | 32 375 (24.60 %) |

Reading: shield labels are good (blocked: 18x LoS, 28x area, 14x trap), but conservative (97 % of blocked headings
give no LoS in 12 decisions). 342 LoS from allowed headings is the gap a learned per-heading outcome model could close.
Not done: the per-heading outcome model on this data; the intent-conditioned JEPA (not needed, see hindsight).

Name: the full JEPA-style arm `shtfcf` (shadow shield + trap head + feature head + counterfactual terms) is called
**SAPT, Shield-Aware Predictive Training**, in the report. It is not a pure JEPA: its targets are observed values, not
the output of a slow encoder copy (that pure-JEPA arm is `lat`).

JEPA bug hunt (2026-11-30, hail-mary, read-only; `agent_notes/JEPA_BUGHUNT_2026-11-30.md`): no bug in the training code.
- Shield corrections with the shield on (set C, seeds 7 / 11 / 13): SA policy 12.6-12.9 %, fcf 13.2 / 13.3, lat 13.5 / 13.5,
  sh 10.0 / 10.3, sht 7.6 / 7.9, SAPT (shtfcf) 6.7-7.0 %. The shadow-shield cost and the trap target make the drop. The clean rate
  with the shield does not rise. One training run per arm.
- Caveat for the no-shield rows (set A) of sh / sht / SAPT: their model files store `mask_area_goal 1` and
  `mask_goal_slow 1`, and both rules act with `--heading-mask 0`. Thus these rows are not policy-only, and the set-A gain
  of SAPT over the SA policy (+0.01 to +0.77 clean) was not policy-only.
  Check, job 220174 (MA seed 13, 600 episodes, one node, no shield, paired against SAPT with both rules on):
  | Run | clean % | goal % | intr | area | sector | time s |
  |---|---|---|---|---|---|---|
  | SAPT, both rules on (as in set A) | 96.87 | 99.83 | 0.0200 | 0.0225 | 0.0063 | 1002 |
  | SAPT, goal-slow off | 96.83 | 99.83 | 0.0203 | 0.0225 | 0.0063 | 1002 |
  | SAPT, both rules off (policy only) | 96.88 | 99.78 | 0.0190 | 0.0322 | 0.0068 | 1004 |
  | SA policy (policy only) | 96.77 | 99.83 | 0.0207 | 0.0265 | 0.0038 | 960 |
  Reading: the two rules do not change the clean rate (+0.02 [-0.13, +0.17]). The area-goal rule lowers the area events
  (0.0322 -> 0.0225); thus set-A area values of SAPT are too low. Policy only, SAPT and the SA policy are level on seed 13
  (clean +0.11, inside the noise of the SA-policy row, -0.10 [-0.58, +0.38] against SAPT with rules). Not checked: seeds 7 / 11 / 17.
- Arm lat: the latent target collapsed (spread of the aircraft token outputs 0.153 -> 0.033); its result is not a general JEPA result.
- Gradient share of the heads into the encoder: at most 0.2 of the PPO gradient norm (logged median 0.10-0.15).
- Figure: `figures/jepa_method.png` (SAPT only), caption `figures/jepa_method_caption.md`.

## 5. Main pitfalls (for the discussion)

- The shield does most of the work: policy alone 84.6 % clean (SA), 96.4 % (MA).
- Each trap choice is a trade between area entry, sector exit and LoS; no order of these gains clean.
- Gap to the board top is area entries (SA about 0.010 against 0.003; MA 0.0100 against 0.0056-0.0064). The goal rescue adds area entries.
- Gains found on tuning seeds can be selection noise (SA P2 + P7: -8 on tuning, nothing on 7 / 11).
- Node effect: the same set gives other event counts on another CPU type (MA seed 7: 0 or 2 intrusion flights).
- MA goal misses come from the route planner (long routes, margin list). The goal rescue removes most of them (1 miss per 20 000 flights on seeds 7 / 11; 0 on seed 42).
- 0 intrusions on every seed and node is not sure.

## 6. Three-seed tables (seeds 7 / 11 / 42, 1000 episodes per seed)

See `THREE_SEED_TABLES.md` (built with `tools/final_tables.py`).

## 7. Goal rescue (MA)

See `GOAL_RESCUE.md`.

## 8. Levers after the goal rescue (MA, 2026-11-30): all fail

Aim: beat the third place on area, sector and time. Details: `MA_LEVERS_NEGATIVE.md` (jobs 214737-214740, 214950/1).
| Lever | Result on seeds 13 / 17 (x2000, paired) |
|---|---|
| Escape-heading check (j22) | adds intrusions (10 pairs in 10 runs, reference 0); sector about -15 %, not clear |
| Weaker goal rescue | area -3 to -12 % only without the rescue, then goal misses 11 / 15 on seed 17 (limit 6) |
| Speed floor | time change below 1 s (the policy already flies at full speed); one more intrusion pair |

Area split of the final (events, seeds 13 / 17): start inside an area 66 / 117, cross rule 70 / 104, trap fallback 39 / 61, other 37 / 24.
Area below 0.0064 with goal >= 99.93 % is not reachable with these levers. The time gap (983 against 957 s) is path length.
Node effect: the final has one intrusion pair on seed 13 on gpu30 (EPYC 9534) and 0 on gpu16. "0 intrusions" holds for the seed-42 run on its node, not on every node.
Side finding: BlueSky rejects a heading command at rare times (NaN heading, "txt2hdg needs either a float"); also in sets without the new flags. Cause found and fixed on 2026-11-30: see section 9.

## 9. Bug fixes and code simplification (2026-11-30)

### MA (branch `final-ma`, pushed; details `agent_notes/MA_BUGFIX_SIMPLIFY_2026-11-30.md`)
- The branch now holds only the MA evaluation code. `envs.py` 1927 -> about 977 lines, `heading_mask.py` 943 -> about 560,
  `competition_eval.py` 436 -> 189. 34 shield flags; each default is the final value (GRAB_s10p6_k15).
- Bug "txt2hdg": the heading text had an exponent for very small headings; BlueSky dropped the command. Fixed.
- Paired runs, old snapshot j20 against the new code, one node (EPYC 7543):
  | Job | Scenarios | Flights equal | Clean % old / new |
  |---|---|---|---|
  | 218188, 218402 | seed 13, 2000 episodes | 20 000 of 20 000 | 99.12 / 99.12 |
  | 218188, 218402 | seed 17, 2000 episodes | 19 990 of 20 000 | 98.91 / 98.91 |
  The 10 different flights are episode 285 of seed 17: j20 drops one heading command there, the new code sends it.
- The seed-42 logs of job 214336 have no txt2hdg error and no traceback. Thus the MA seed-42 row and the MA videos (j20) stay valid for the final code.
- Known limit, not fixed: slow closure on seed 13, episode 1680 (a fix changes flights and needs a new evaluation).

### SA (branch `final-sa`; in progress)
- Study code removed (76 -> 34 flags). The txt2hdg fix as for MA.
- Four fixes that change flights: tie rule of the heading choice (angle wrap), trap fallback (static path test at the
  speed of each candidate), two-step look-ahead with the segment test, three edge cases in `lidar.py` / `route.py`.
- Decision of the user: keep the fixes. Snapshot `tpioger/hm/snap/fs_ball`; same G1x flag line, same model.
- Open: paired runs sa2_f15 against the fixes (jobs 218526-218529, seeds 13 / 17 / 7 / 11, 2000 episodes) and a new SA
  seed-42 run on fs_ball. Until then the SA rows in this report come from snapshot sa2_f15 (code before the fixes).

