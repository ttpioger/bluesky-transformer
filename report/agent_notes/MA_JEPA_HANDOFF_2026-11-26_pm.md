# Addendum to HANDOFF_2026-11-26.md, state at 13:10 (session "hail-mary", MA shield + JEPA)

Read HANDOFF_2026-11-26.md first. This file holds only what changed after 11:00.

## Targets (relayed by claude-daic as user requests, 2026-11-26; not confirmed by the user in this session)
- MA: intrusions 0.0000 and goal 100 % are the main targets. Rank every MA table by: intr (flights + events), goal
  misses, clean, area, sector, time. Add trap counts (traps per 1000 flights, flights with >= 1 / >= 2 traps).
- Decisions only on paired differences inside ONE job (one node). The same final set on the same seed gave 2 to 11
  intrusion flights on different CPU types. Finalists: 7 / 11 with 2000 episodes per seed.
- Queue: fair share is low (0.025). 64-core jobs do not start (estimate: next day). Use 32-core jobs, few lines.
- Rule check: a submit of a real test together with its smoke run was denied by the permission system. Smoke first.

## Results on 13 / 17 x600 (all paired vs the final set in the same job)
- P2 route-fast 0.05-0.5: no gain. P3 cluster yield: more intrusions, rejected. P4 trap hold 4 / 5 NM: fires 0-1
  times, no effect. Oneway-slow, trap rules 6, pref 8 NM: worse or no gain. Traffic mask 6 / 6.5 / 7 NM and horizon
  150 / 180 s: rejected (more traps, more goal misses).
- L5 / L6 (`--mask-trap-los-nm 5 / 6`): -2 intrusion flights of 6000 on both seeds (L6: -2 / -4), +1 to +7 area
  flights, clean -0.05 / 0.00 (L5). Goes to 7 / 11.
- P1 orbit breaker: N12 no gain; N6 hold12 fixes 9 of 23 goal misses, +2 new per seed, clean +0.08 / +0.03;
  N3 / N4 raise intrusions; route guard 0: goal misses unchanged.
- ROOT CAUSE of the goal misses (logger 187742, planner trace 187757, geometry check seed 17 episode 130): the route
  planner returns the first plan of its margin list. Margin 1.25 km closes a 2 km passage between an area tip and the
  sector edge -> way around 485 km (202 km with margin 0.6 km). The short plan appears only while the one-way rule
  closes another passage; the route jumps back when the yield ends; then the progress guard switches the route off.

## Code (worktree bluesky_jepa, nothing committed)
- j12 = P1 / P3 / P4 flags. j13 = j12 + H2s training code. j14 = j13 + turn head + breaker options
  (`--mask-orbit-sticky / -guard / -deadline / -clear-km`) + planner options (`--mask-route-levels 5|6`,
  `--mask-route-hyst 1.25`) + JEPA tie-breaker (`--jepa-tie 1 --jepa-tie-model FILE --mask-jepa-tie T
  [--mask-jepa-prog W]`, class RiskTableFn). After j14 (worktree only): `--jt-prog W` (no-progress head in the table).
- Identity: j12 and j14 with options off = j10 on 600 of 600 flights (jobs 187502, 188042).
- Merged tree JEPA + SA final shield: `claude_tools/jepa_merge_sa.sh NAME` (3-way merge on fc33b6e). sj1 = j13 merge
  (identity job 187571: SA 300 / 300, MA 600 / 600). sj2 = + turn head.
- Tools: jepa_sum_intr.py (intr-first table with traps), jepa_orbit_miss.py / jepa_orbit_tl.py (logger files),
  jepa_route_dbg.py + .sh (planner trace), jepa_diag_p1.py + .sh, jepa_p_smoke2.sh, jepa_eval_same4.sh (64 cores; do
  not use while the fair share is low).

## Training arms
- H2 (shtfcfv, j11): job 187510 on gpu46 since 11:19, 1M steps, end about 14:30-15:00. Model: runs/jepa_h2/models/.
- H2s (arm h2s in jepa_arms3.inc, script jepa_multi3.sh, snapshot j13): CPU check 187564 and GPU smoke 187597 clean.
  Long run 187734 waits for H2 (dependency), 1M steps, about 5.5 h on gpu46.
- SA-H2s (arm sah2s in jepa_arms_sa.inc, script jepa_sa_train.sh, snapshot sj2): mining 187736 (seeds 19 / 23 / 29 /
  31 x300, SNga4sgx) -> pool job 188111 -> check job 188112 (jepa_check_sah2s.sh). Then smoke, then 300-400k steps
  (SA shield is slow: 300 episodes = 50 min on 16 workers). Tests asked: seeds 101 / 109 + 13 / 17 under SNga4sgx,
  SA tie-break with the progress head, head accuracy. hail-mary-sa runs the replay / classifier (sa2_rep.sh, sa2_cls.py).
- H1: last, first to drop.

## Open jobs and next steps
1. 188117 / 188118 (p1c_a.txt) and 188119 / 188120 (p1c_b.txt): 13 / 17 x600 on j14: P1 options, route levels,
   hysteresis, combinations, + L5. Pending (priority). Table: jepa_sum_intr.py on the result files.
2. After H2 ends: H3 (d) = final set + JEPA tie-breaker with the H2 heads, thresholds 2-3 values, with and without L5,
   13 / 17 x600 (smoke of the code path passed in 188042 with the smoke model).
3. Finalists on 7 / 11 x2000 same node: final set, L5, L6, best P1 / planner set, combination, H3 (d) if it helps.
4. Send every table to claude-daic (intr first, traps, goal misses split route off / on, leaderboard line).

## State at 18:25 (after an SSH drop; watchers restarted)

Deadline for final results: Sunday 2026-11-29 (relayed by claude-daic).

Results since 13:10 (all sent to claude-daic):
- 13 / 17 x600, planner + breaker (jobs 188117-188120, 188155 / 188156): breaker + guard + sticky (OB6GS) = goal
  misses 10 -> 4 / 13 -> 11, clean +0.12 (sig) / +0.03. Route levels 6 (+ hyst) fix goal misses (3 / 3 with the
  full set) but raise sector exits and traps. `--mask-route-sector-km`: worse. Earlier triggers N3 / N4: more intr.
- 7 / 11 x2000 finalists part 1 (188157 / 188158): L5 = intr flights 17 -> 10, 28 -> 12 (seed 11 sig), clean level.
  OB6GS = goal misses 52 -> 38, 37 -> 25, clean +0.08 / +0.07 (both sig). OB6GS + L5 = 19 / 12 intr flights, clean
  +0.07 / +0.08.
- 7 / 11 x2000 part 2 (188306 / 188307): OB6GS raises intr flights on seed 7 (+8, sig; +6 in part 1) and lowers
  them on seed 11 (-2). + deadline 0.8: goal misses 30 / 22, clean +0.07 / +0.11 (seed 11 sig), intr +11 (sig) / -6
  (sig). Route levels: goal 99.88-99.92 but sector 0.0015-0.0021; clean level with P1 alone.
- Interim recommendation: adopt L5; P1 (+ deadline) only if its intr cost on some seeds is accepted; route levels =
  report material.
- H2 done (187510; models runs/jepa_h2/models/jepa_h2.pt, _best.pt). H3 (d) tie-breaker with H2 heads (188173 / 4):
  no gain. H3 report arms (a)-(c) (188449 / 188450): reduced rules lose 1.4-1.8 clean points with the route
  reference (6-11 without); the learned search adds nothing (all candidates blocked in 91-93 % of its blocks).
  The H2 model needs the shield half as often but is not cleaner.
- SA-H2s trained (188134, 400k steps; runs/jepa_sah2s/models/jepa_sah2s.pt). Heads: no-progress head learns well
  (0.80 on positives vs 0.02); turn head has no skill. SA evaluation (188850-188853, 1400 flights): policy level
  with sa_route_ft_final; the tie-break with the no-progress head (`--jepa-tie 1 --jepa-tie-model jepa_sah2s.pt
  --jt-prog 1.0 --mask-jepa-tie 0.05`, snapshot sj3) fixes both circling flights (101 / 371, 109 / 377), clean level.
- SA facts: competition_eval flies SA in ONE process; use jepa_eval_sa_par.sh (all lines at once on one node).
- Branching data tool: claude_tools/jepa_branch.py + jepa_branch.sh (fork at the branch point, exact; check child).
  1-decision forcing has no signal; hold = 3 has (area entry depends on the heading at 20 % of the branch points; all
  area entries and 97 % of the traps come from headings the shield blocks; no LoS in 475 children).

Open at 18:25:
1. 187734 H2s training (gpu46, since 14:39, end about 20:15). Then: H3 (d) and (c) again with the H2s heads; H2s
   policy under the final set and without shield, 13 / 17 then 7 / 11.
2. 189319 (seed 13, running since 18:03) / 189320 (seed 17, pending, estimate 20:21): 2000 episodes, breaker
   variants (no sticky, clear-km 30 / 50) against its intr cost. Then ONE last 7 / 11 x2000 job: final set, L5,
   L5 + best breaker variant (+ deadline).
3. 189490-189493: SA blind check of the progress tie-break (seeds 7, 11, 131, 137 x1000; reference, T 0.05, T 0.02).
4. Branching long run (GO from claude-daic): start when 189320 runs:
   `cd claude_tools; for S in 19 23 29 31; do BR_PER=50 sbatch --nice=1000 --exclude=gpu46 --array=0-7 --time=04:00:00 \
    --export=ALL,BR_PER=50 jepa_branch.sh $S 0 0 long1 hold=3 max_ep=40 p_trap=1.0 p_near=0.06 p_corr=0.02 p_rand=0.004 par=2 max_s=12600; done`
   Output: tpioger/jepa/branch/long1/br_s<SEED>_e<A>_<B>.pkl (saved after each episode).
5. H1: last.

## State at 21:15

New targets (relayed by claude-daic at 20:05): intrusions 0.0000, goal 100 %, sector exits 0.0000, then the lowest
flight time. Rank: intr > goal > sector > clean > area > time.

Results since 18:25 (all sent to claude-daic):
- SA blind check of the progress tie-break (189490-189493; 7 / 11 / 131 / 137 x1000): goal misses 3 -> 1, but later
  intrusion flights +6 (T 0.05) / +11 (T 0.02) over 4000 flights, same sign on all seeds. Not for the SA final set.
- Breaker tuning 13 / 17 x2000 (189319 / 189320): the full breaker changes intr flights by +14 (seed 13, sig) / -8
  (seed 17, sig). With `--mask-orbit-clear-km 30`: +3 / -5 (not sig), goal misses 43 -> 35 / 56 -> 44, clean +0.07
  (both sig). Best breaker variant = OB6GSD_c30 (`--mask-orbit-break 6 --mask-orbit-hold 12 --mask-orbit-guard 1
  --mask-orbit-sticky 1 --mask-orbit-deadline 0.8 --mask-orbit-clear-km 30`).
- H2s trained (187734; runs/jepa_h2s/models/jepa_h2s.pt, validation with acting shield 98.8-99.0 %).
- Intent sharing is ON in the final set (`--mask-intent 2`). Not in the prediction: route corners and commanded
  speed of the other aircraft, their later shield reactions.

Code: snapshot j15 = j14 + `--jt-prog`. Snapshot j16 = j15 + MA port of the SA sector options:
`--mask-trap-noexit 1` (trap fallback level 1 = area entry only, never a sector exit) and `--mask-sector-back 1`
(outside the sector the request = the reference direction). Identity j16 = j10: 600 / 600 (smoke 191068); sector-back
fires in smoke 191138. Note: in the MA code `--mask-trap-rules` bit 4 = "slow first" (not the SA meaning).

New tools: claude_tools/jepa_hind.py + jepa_hind.sh (hindsight classifier: scout child per episode, then forks at
2 / 4 / 8 / 16 / 32 decisions before each event, 12 headings x 3 speeds + 2 speed-only children per aircraft of the
event; goal misses: children with other option sets + route geometry), jepa_hind_sum.py (classes: free / speed /
blocked / trade / none; tags of the track change before an intrusion: trap / shield / ref / policy / speed / start).
One decision = 10 s. Smokes 191069 / 191070 / 191139 / 191140: fork check exact, 2.7-3.0 s per child.

Open at 21:15:
1. 191207 (seed 13) / 191208 (seed 17): hindsight arrays, 40 tasks x 50 episodes, candidate = final set + L5 +
   OB6GSD_c30, output tpioger/jepa/hind/cand1/ (summary_s13.txt / summary_s17.txt written by the watcher). Send the
   share of events per class to claude-daic. It decides on (a) intent extension with route corners / speed,
   (b) intent-conditioned world model (only if the classes show that later shield reactions matter).
2. 191209 (seed 13) / 191210 (seed 17): sector test x2000 on j16, tasks/sec.txt (final set, L5, L5_NX, L5_NXSB).
3. 190423 (seed 13) / 190424 (seed 17, running since 21:06): H2s evaluation x600, tasks/h2s.txt, snapshot j15.
4. 190152-190155: branching arrays (tag long1), end about 22:40.
5. Then ONE last 7 / 11 x2000 job on j16: final set, L5, L5 + OB6GSD_c30, + the sector options if they pass.

## State at 22:30

Results since 21:15 (all sent to claude-daic):
- Branching long run complete (190152-190155): 18 969 branch points, 360 411 children, 32 files in
  tpioger/jepa/branch/long1. Free headings: LoS 0.15 %, area 0.42 %, trap 1.75 %. Blocked headings: LoS 2.67 %,
  area 11.78 %, trap 24.60 %.
- H2s evaluation 13 / 17 x600 (190423 / 190424): no line beats the final set. H2s policy without shield: intr
  flights 63 / 100 vs 113 / 117 (SA policy), goal misses 1-2 vs 9-10; under the full shield: level. Tie-breaks and
  search: no gain. Nothing goes to 7 / 11.
- Hindsight classification, seed 13, 1800 episodes (candidate L5 + OB6GSD_c30): 5 intrusion pairs, all grazes
  (4.75-5.05 NM), all avoidable. ROOT CAUSE: the traffic mask leaves out aircraft that are already nearer than
  `--mask-intr-nm` 5.5 NM, and the final MA set has `--mask-near-nm 0`: between 5.0 and 5.5 NM the shield does not
  see the other aircraft. Speed changes of the others explain 0 of 5.
  Goal misses 24: RL6H fixes 16 (7 with no new event). Sector exits 12: all avoidable.

New code: `--mask-near-floor-nm` (port of the SA rule) in the worktree; snapshot **j17** = j16 + this option.
New tools: `claude_tools/jepa_hind_intr.py` (per-decision table of each intrusion), `jepa_hind_pred.py` (what the
shield model predicted 20-90 s before; cause of the first new command), `jepa_p_smoke5.sh` (smoke of j17).
Task file `tasks/near.txt`: F_SAref, L5OB, L5OB_N52 (near 5.2 / floor 5.03), L5OB_N53 (5.3 / 5.1), L5OB_N55
(5.5 / 5.2), L5_N52.

Open at 22:30:
1. 191871: smoke of j17 (100 episodes). If clean: submit near.txt on 13 / 17 x2000 (snapshot j17, one job per seed).
2. 191207 / 191208 + 191851 / 191852 (8 tasks again; node gpu50 failed them): hindsight arrays; watcher prints the
   class tables to tpioger/jepa/hind/cand1/summary_s13.txt, summary_s17.txt, summary_all.txt. Then run
   `jepa_hind_pred.py` on all files and send the shares to claude-daic.
3. 191209 (seed 13, runs) / 191210 (seed 17, pending): sector test (sec.txt, j16).
4. Last 7 / 11 x2000 job on j17: final set, L5, L5OB, + near rule and sector options if they pass.

## State at 00:05 (Friday 2026-11-27)

Results since 22:30 (all sent to claude-daic):
- Smoke of j17 clean (191871): identity 1000 / 1000 with the option off; the near rule changes 10 of 1000 flights.
- Hindsight classification 13 / 17 x2000 complete (tpioger/jepa/hind/cand1/summary_all.txt; candidate L5 +
  OB6GSD_c30; 40 000 flights): intr 9 pairs, all avoidable grazes (class A blind band 5.0-5.5 NM: 7; class B trap
  fallback accepts 5.0 NM: 2; speed changes of the others: 0). Sector exits 35: all avoidable (30 of 35 from 80 s
  before). Area flights 251: 141 start geometry, 22 no escape, 84 avoidable. Goal misses 70: RL6H reaches the goal
  in 48 (25 with no new event; 11 other flights lose the goal), 19 fixed by no tested option.
- Sector test 13 / 17 x2000 (191209 / 191210, sec.txt, j16): L5_NX / L5_NXSB cut sector exits 0.0006 -> 0.0001 and
  0.0009 -> 0.0002, but intr flights +4 (ns) / +12 (sig) vs L5, area flights +20 / +14, clean -0.05. NOT for the
  final set under the rank intr > goal > sector.

Open at 00:05:
1. 191882 (seed 13) / 191883 (seed 17): near rule, tasks/near.txt, j17, x2000. Watcher prints tables vs F_SAref
   and vs L5OB.
2. 191961 / 191962: trap distance 5.2 / 5.5 with and without the near rule, tasks/tlos.txt, j17, x2000.
3. Then the last 7 / 11 x2000 job on j17: F_SAref, L5, L5OB, + the best near / trap-distance lines. Table rank:
   intr > goal > sector > clean > area > time. Send the final MA recommendation; seed 42 only by claude-daic.

## State at 01:41 (Friday 2026-11-27)

Near rule test 13 / 17 x2000 (191882 gpu33 / 191883 gpu31, snapshot j17, tasks/near.txt). Columns: intr flights | goal miss | sector | clean % | area fl.
- F_SAref: 29 | 44 | 0.0004 | 99.08 | 110 // 27 | 55 | 0.0007 | 98.94 | 142
- L5OB: 22 | 32 | 0.0008 | 99.12 | 110 // 8 | 38 | 0.0006 | 99.04 | 138
- L5OB_N52 (`--mask-near-nm 5.2 --mask-near-floor-nm 5.03`): 10 | 30 | 0.0008 | 99.19 | 110 // 4 | 39 | 0.0006 | 99.06 | 136
- N53 (5.3 / 5.1) and N55 (5.5 / 5.2): same intr flights as N52. L5_N52 (no breaker): 8 | 41 // 6 | 54 (more goal misses).

Trap distance test 13 / 17 x2000 (191961 gpu25 / 191962 gpu32, j17, tasks/tlos.txt). Same columns.
- F_SAref: 20 | 43 | 0.0003 | 99.09 | 118 // 27 | 55 | 0.0007 | 98.94 | 142
- L5OB: 10 | 32 | 0.0008 | 99.14 | 117 // 8 | 38 | 0.0006 | 99.04 | 138
- L5OB_T52 (`--mask-trap-los-nm 5.2`): 2 | 33 | 0.0011 | 99.16 | 114 // 6 | 40 | 0.0008 | 99.03 | 140
- L5OB_T55: 6 | 32 | 0.0012 | 99.11 | 120 // 6 | 41 | 0.0011 | 99.00 | 145
- L5OB_N52_T52: 0 | 32 | 0.0011 | 99.17 | 114 // 0 | 38 | 0.0009 | 99.03 | 143   <- candidate (0 intr flights on both seeds)
- L5OB_N52_T55: 0 | 31 | 0.0011 | 99.14 | 121 // 0 | 40 | 0.0011 | 99.01 | 145
- Paired N52_T52 vs L5OB: intr -0.50 /1000 [-0.81, -0.19] // -0.40 [-0.68, -0.12] (both sig); clean +0.04 // -0.01 (ns).
- Cost: sector exits 22 vs 16 flights (seed 13), 18 vs 12 (seed 17); more trap decisions with an area in the way.
- Note: seed 13 gives other flights on gpu25 (EPYC 7543) than on gpu33 (EPYC 9534): F_SAref 20 vs 29 intr flights.

MA candidate = final set with `--mask-trap-los-nm 5.2` + OB flags + `--mask-near-nm 5.2 --mask-near-floor-nm 5.03`, snapshot j17.

Open jobs (submitted 01:40, x2000, j17, watcher prints tables vs F_SAref and vs L5OB_N52_T52):
- 192734 (seed 7) / 192735 (seed 11): LAST job, tasks/last.txt = F_SAref, L5, L5OB, L5OB_N52, L5OB_N52_T52, L5_N52_T52.
- 192736 (seed 13) / 192737 (seed 17): sector test on the candidate, tasks/sec2.txt = F_SAref, L5OB_N52, L5OB_N52_T52, + NX, + SB, + NXSB.
After them: leaderboard line on the 7 / 11 table (`python -m analysis.leaderboard_compare`, from worktree bluesky_jepa), final
recommendation to claude-daic. If a sector line wins on 13 / 17 with 0 intr flights: one more 7 / 11 job with it.

## State at 04:05 (Friday 2026-11-27): LAST 7 / 11 JOB COMPLETE, MA RECOMMENDATION SENT

Last job 7 / 11 x2000 (192734 gpu25 / 192735 gpu35, j17, tasks/last.txt). Columns: intr flights | goal miss | sector | clean % | area fl | time s.
- F_SAref: 17 | 52 | 0.0008 | 98.94 | 140 | 1002 // 26 | 36 | 0.0005 | 98.93 | 155 | 999
- L5: 10 | 50 | 0.0010 | 98.92 | 146 | 1002 // 14 | 34 | 0.0008 | 98.95 | 154 | 999
- L5OB: 14 | 33 | 0.0011 | 99.02 | 132 | 1001 // 10 | 22 | 0.0008 | 99.07 | 141 | 997
- L5OB_N52: 8 | 34 | 0.0011 | 99.05 | 132 | 1001 // 0 | 22 | 0.0008 | 99.11 | 143 | 998
- L5OB_N52_T52: 0 | 31 | 0.0013 | 99.02 | 141 | 1000 // 0 | 23 | 0.0008 | 99.08 | 147 | 997   <- RECOMMENDED (rank intr > goal > sector)
- L5_N52_T52: 0 | 50 | 0.0013 | 98.92 | 151 | 1002 // 0 | 35 | 0.0008 | 98.98 | 161 | 999
- Paired N52_T52 vs F_SAref: intr -0.85 /1000 [-1.25, -0.45] // -1.30 [-1.80, -0.80]; clean +0.07 (ns) // +0.15 (sig).
- Leaderboard (unofficial, not matched): N52_T52 would place 5 of 8 (gap to 3rd +0.43 / +0.37); final set 6 of 8.

MA recommendation = line 5 of tasks/last.txt, snapshot j17. Seed 42 is for claude-daic. Code of j17 is not committed.

Sector test on the candidate 13 / 17 x2000 (192736 gpu31 / 192737 gpu32, tasks/sec2.txt): candidate 2 / 0 intr fl, sector
0.0011 / 0.0009; + NX 6 / 5 intr fl (+0.20 / +0.25 per 1000, borderline sig), sector 0.0001 / 0.0003, area fl +18 / +7;
+ SB alone no effect; + NXSB = NX. Decision: sector rules stay out. No more 7 / 11 job.
Open idea: find why NX adds intrusions (trap fallback, no heading that stays in the sector) and keep the traffic check there.

## State at 04:22 (Friday 2026-11-27)

- claude-daic (04:15) agreed: MA final = L5OB_N52_T52 (line 5 of tasks/last.txt, j17). It runs seed 42 x1000 as job 193942.
  Do not change j17 or jepa_eval_same.sh while that job runs.
- Cause of the intrusions with NX (`--mask-trap-noexit 1`): choose_trap_fb3 drops the headings that leave the sector; with
  no area-entry heading with separation, it falls to level 2 (statically free, predicted loss of separation).
- New rule NX2 = `--mask-trap-noexit 2` (worktree bluesky_jepa, snapshot j18 = j17 + NX2): exit headings are level 1.5
  (after an area entry, before a predicted loss of separation). Smoke 193949 clean (`jepa_p_smoke6.sh`): identity j17 / j18
  1000 / 1000; NX2 differs from NX 1 in 8 of 1000 flights, from the candidate in 0.
- Open jobs: 194030 (seed 13, gpu35) / 194031 (seed 17, gpu31), x2000, j18, tasks/sec3.txt = F_SAref, L5OB_N52_T52, + NX,
  + NX2, + NX2SB, L5OB_N52_NX2. End about 06:05. Rule: NX2 goes in only if intr flights do not rise on both seeds and
  sector exits fall; then one 7 / 11 job. If not, the MA final stays.

## State at 06:10 (Friday 2026-11-27)

- Seed 42 x1000 by claude-daic (193942, gpu35): L5OB_N52_T52 clean 99.23, goal 99.86, intr 0 flights, area 0.0075, sector
  0.0006, time 986, 5 of 8. F_SAref on the same node: 99.24 / 99.88 / 10 intr flights / 0.0076 / sector 0.0000.
- NX2 test 13 / 17 x2000 (194030 gpu35 / 194031 gpu31, j18, tasks/sec3.txt). intr fl | goal miss | sector | clean | area fl:
  candidate 2 | 33 | 0.0011 | 99.18 | 112 // 0 | 38 | 0.0009 | 99.03 | 143
  + NX2 2 | 33 | 0.0008 | 99.14 | 124 // 0 | 41 | 0.0007 | 99.02 | 151
  + NX2 + SB 2 | 31 | 0.0008 | 99.14 | 125 // 0 | 40 | 0.0006 | 99.03 | 151   (clean -0.04 sig on seed 13)
  + NX 6 | 29 | 0.0001 | 99.17 | 130 // 5 | 43 | 0.0003 | 99.04 | 150
  NX2 = sector exit -> area entry; weak gain (40 -> 28 sector flights), area +21 flights. Not recommended unless 7 / 11 is clear.
- Open: 7 / 11 check 194284 / 194285 (x2000, j18, tasks/last2.txt = F_SAref, candidate, + NX2, + NX2SB, + NX, L5OB_N52).

## State at 06:12 (Friday 2026-11-27)

- `jepa_hind_sum.py` has a new block (trap state before area / sector events). Result on hind/cand1 (L5 + breaker, 13 / 17):
  sector exits 35: all with trap fallback in the last 3 decisions. Area flights 251: 141 start geometry; of the other 110,
  56 with trap fallback, 54 with no trap and no shield correction (inference: goal inside an area; 20 of them have no
  escape at leads 4 / 16). Avoidable part = about 56 area + 35 sector flights per 40 000 = 0.23 clean points, all level-1
  choices of the trap fallback. A gain needs fewer traps, not a new order of the fallback levels.
- Goal target: old 7 / 11 result (188306 / 188307): RL6H + breaker = goal misses 19 / 19 vs 30 / 22, time -10 s, sector
  0.0021 / 0.0018, clean level. Never run with the near rule + trap distance 5.2.
- Open jobs: 194284 / 194285 (7 / 11, NX2 check, tasks/last2.txt, end about 07:50); 194288 / 194289 (13 / 17, route
  levels on the candidate, tasks/rl.txt = F_SAref, candidate, + RL6, + RL6H, + RL6H_NX2SB, + RL6H_NX; j18).
  Rule: a route-level line goes to 7 / 11 only if intr flights do not rise and goal misses fall on both seeds.

## State at 08:00 (Friday 2026-11-27)

- NX2 check 7 / 11 x2000 (194284 gpu35 / 194285 gpu31, j18, tasks/last2.txt): NX2 REJECTED. Against the MA final: intr
  equal (2 / 0), clean -0.05 / -0.06 (both sig), sector flights 18 -> 8 / 16 -> 12, area flights +19 / +17. NX: intr +2 / +8.
  MA final on these nodes: 2 | 32 | 0.0009 | 99.00 | 152 // 0 | 23 | 0.0008 | 99.08 | 147 (seed 7 depends on the CPU type:
  gpu25 gave 0 intr flights and 99.02). MA final stays L5OB_N52_T52 (j17). No sector rule goes in.
- Open: route levels 13 / 17 (194288 seed 13 complete, 194289 seed 17 on gpu28, end about 08:30 to 09:00), watcher prints both.

## State at 09:13 (Friday 2026-11-27)

- Route levels on the MA final, 13 / 17 x2000 (194288 gpu32 / 194289 gpu28, j18, tasks/rl.txt). intr fl | goal miss | sector | clean | time:
  candidate 2 | 33 | 0.0011 | 99.18 | 998 // 0 | 41 | 0.0009 | 98.98 | 1005
  + RL6 (`--mask-route-levels 6`) 2 | 28 | 0.0014 | 99.19 | 995 // 0 | 30 | 0.0015 | 98.97 | 1002
  + RL6H (+ `--mask-route-hyst 1.25`) 2 | 32 | 0.0016 | 99.12 | 990 // 0 | 28 | 0.0019 | 98.97 | 996
  + RL6H + NX2SB / + NX: clean -0.14 (sig) / -0.09, or intr +14 flights (NX, seed 17). Out.
  RL6: goal misses fall on both seeds, intr equal, clean equal, sector flights +6 / +12. Passes the rule.
- Open: 7 / 11 check 194956 (seed 7, gpu35) / 194957 (seed 11, gpu25), x2000, j18, tasks/last3.txt = F_SAref, candidate,
  + RL6, + RL6H. The watcher prints the tables and the leaderboard lines. If RL6 holds: propose "MA final + RL6" as an
  option (goal against sector at equal clean; the user decides; seed 42 by claude-daic).

## State at 10:48 (Friday 2026-11-27): ROUTE LEVELS ON 7 / 11 COMPLETE, MA FINAL UNCHANGED

Jobs 194956 (seed 7, gpu35) / 194957 (seed 11, gpu25), x2000, snapshot j18, `tasks/last3.txt`, all tasks exit 0.

intr fl | goal miss (route off/on) | sector | clean | area fl | time, seed 7 // seed 11:
- F_SAref        28 | 53 (36/17) | 0.0007 | 98.88 | 141 | 1002 // 28 | 37 (26/11) | 0.0005 | 98.94 | 145 | 999
- L5OB_N52_T52    2 | 32 (19/13) | 0.0009 | 99.00 | 152 | 1001 //  0 | 22 (11/11) | 0.0008 | 99.08 | 148 | 998
- + RL6           0 | 29 (26/3)  | 0.0018 | 98.94 | 157 |  998 //  0 | 20 (18/2)  | 0.0015 | 98.98 | 157 | 995
- + RL6H          0 | 28 (23/5)  | 0.0021 | 98.89 | 160 |  991 //  0 | 20 (18/2)  | 0.0016 | 98.98 | 154 | 989

Paired vs L5OB_N52_T52: RL6 clean -0.06 [-0.13, +0.02] / -0.10 [-0.18, -0.03] (sig on 11); intr -0.10 /1000 (ns) / 0.00.
RL6H clean -0.11 (sig) / -0.10 (sig).
Sum of 13 / 17 / 7 / 11 (80 000 flights): RL6 = 21 fewer goal misses (128 -> 107), about 50 more sector exit flights (74 -> 124).
Leaderboard (unofficial, offline snapshot, not matched): L5OB_N52_T52 6 of 8 (seed 7) / 5 of 8 (seed 11); RL6, RL6H, F_SAref 6 of 8.

Decision (mine, sent to claude-daic 10:48): the MA final stays L5OB_N52_T52 (line 5 of `tasks/last.txt`, snapshot j17).
RL6 is only an option if the user puts goal before clean and sector: line 3 of `tasks/last3.txt` on snapshot j18.
No MA shield test is open. No job runs. Nothing is committed (a commit needs the user).
Not done: H1 (95 % hard starts), H2 / H3 beyond the results recorded above in this file.
