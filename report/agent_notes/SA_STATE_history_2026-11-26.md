# hail-mary-sa: state (written Wed 2026-11-25, before a usage-limit stop)

Mission and rules: `/tudelft.net/staff-umbrella/rlml/tpioger/SA_HAILMARY_HANDOFF.md`.
Goal: best SA clean % for the seed-42 table on Fri 2026-11-28 evening. `claude-daic` runs seed 42.
Rule of `claude-daic`: send a set only if it beats LK30k25 on seeds 7/11 (86.10 / 88.20), paired.

## Code
- Worktree (uncommitted): `/tudelft.net/staff-umbrella/rlml/bluesky_sa2`. It equals snapshot `sa2_f5`.
- Snapshots (code roots): `tpioger/hm/snap/sa2_f4` (rollout, goal cut, near floor), `sa2_f5` (+ `--mask-via-plan`).
- Tools: `tpioger/sa2/tools/` (`sa2_eval.sh`, `sa2_rep.sh`, `sa2_replay.py`, `sa2_an.py`, `sa2_view.py`, `sa2_far.py`).
- Summary: `cd /tudelft.net/staff-umbrella/rlml/tpioger && /home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python claude_tools/hm_sum.py LK30k25 TAG... --env sa --seeds 13 17 --eps 600` (7/11: `--seeds 7 11 --eps 1000`).

## Flags
- B: `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-route-km 3`
- L: `--mask-look-s 30 --mask-look-km 25` (B + L = LK30k25, the current candidate; seed 42: 87.1 clean, place 8 of 10)
- V: `--mask-via-s 300 --mask-goal-cut 2 --mask-far-fb 1 --mask-near-nm 5.2 --mask-near-floor-nm 5.03`
- `S2v300fbg2n` = B L V (snapshot `sa2_f4`). `S2v300fbg2np1` / `p2` = B L V `--mask-via-plan 1` / `2` (snapshot `sa2_f5`).

## Results on 13/17 (600 episodes, paired vs LK30k25 = 85.33 / 85.67)
- `S2v300fbg2n`: 86.17 / 86.67 (+0.83 / +1.00; flights +7/-2, +12/-6). Best so far. No single-seed CI excludes zero.
- `S2v300fbf240`: +0.50 / +1.00. `S2v300`: +0.33 / +0.67. `S2g2n`: +0.17 / +0.50. `S2n52`: +0.00 / +0.50.
- Negative: far tier alone (`S2f240` -0.17 / -0.67), hold (`S2h1` -0.50 / -0.17), `S2f240h1` -1.50 / -1.83.

## Finding
The rollout model may turn the full circle step by step. The real shield stays within +-90 deg of the route bearing.
So the rollout calls some headings safe that the real shield cannot follow (seed 17: episodes 250, 518, 150).
`--mask-via-plan` lets the real shield continue the plan of the last decision.
Replay screen (biased, mechanism check only): plan 1 repairs 21 of 47 failed flights, keeps 14 of 16 lost flights clean,
120 of 120 clean flights stay clean. Plan 2: 22, 15, 119.

## Results after the state save (Wed 2026-11-25 evening)
- 13/17: `S2v300fbg2np1` 86.67 / 87.17 (+1.33 [+0.30, +2.36], +1.50 [+0.24, +2.76]; flights +9/-1, +12/-3).
  `S2v300fbg2np2` 86.33 / 87.83 (+1.00, +2.17; +8/-2, +13/-0; goal 99.00 / 99.17). `S2v300fbf240g2n` +1.00 / +1.33.
- 7/11 (1000 episodes, paired vs LK30k25 = 86.10 / 88.20): `S2v300fbg2n` 87.20 / 89.20
  (+1.10 [+0.16, +2.04], +1.00 [+0.04, +1.96]). `S2g2n` 86.60 / 88.20. Flags + snapshot `sa2_f4` sent to `claude-daic`.
- Placement of `S2v300fbg2n` (offline, leaderboard snapshot 2026-11-21): 7 of 9 (seed 7), 4 of 9 (seed 11), not matched.

## Results Wed 2026-11-25 late evening
- 7/11 (1000 episodes, paired vs LK30k25 = 86.10 / 88.20):
  `S2v300fbg2np1` 87.80 / 89.70 (+1.70 [+0.73, +2.67], +1.50 [+0.56, +2.44]; goal 99.60 / 99.50; time 1029 / 1029 s).
  `S2v300fbg2np2` 88.20 / 89.50 (+2.10 [+1.05, +3.15], +1.30 [+0.36, +2.24]; goal 99.60 / 99.60; time 1034 / 1034 s).
  `S2v300fbf240g2n` 87.50 / 89.40 (+1.40, +1.20).
- 7/11 paired vs `S2v300fbg2n`: plan 1 +0.60 [-0.18, +1.38] / +0.50 [+0.06, +0.94]; plan 2 +1.00 [+0.27, +1.73] / +0.30 [-0.35, +0.95].
  Plan 2 vs plan 1: +0.40 [-0.08, +0.88] / -0.20 [-0.75, +0.35] (no difference).
- 13/17: `S2v300fbf240g2np1` 87.00 / 87.67 (+1.67 [+0.54, +2.79], +2.00 [+0.79, +3.21]; best on 13/17).
  `S2v300fbf240g2np2` 86.67 / 87.17 (+1.33, +1.50).
- `claude-daic` agreed: one seed-42 run for the one final set; choose on 7/11 only; it passes the rule question to the user.

## New targets (user order via `claude-daic`, Wed 2026-11-25 about 21:15) and shared rules
- Target 1: missed goals (goal 99.6 % vs 100.0 % for the leaders; equal clean % is ranked on goal %).
- Target 2: late squeezes. Finding: with plan 1 almost none are left (37 of 40 analysed later LoS have no safe heading
  at any decision). The largest avoidable class left is area clips: 11 of 3200 flights, 0.1-1.9 s, 3-74 m deep.
- Shared rule (jepa session, user order): node effect. Fly the reference and the candidates in ONE job on ONE node
  for the final choice on 7/11. Training scenarios only from seeds 19/23/29/31 (no SA training now).
- Replay of the 17 missed-goal flights of plan 1 (four seeds): `--mask-area-goal 1 --mask-route-guard 2
  --mask-route-budget 0.8` reaches 16 goals, 11 flights clean; with `--mask-area-goal 2`: 17 goals, 11 clean.
- New code (worktree = snapshot `sa2_f6`): `--mask-seg 1` (static path test on the segments between sample points).
- Tools added: `tools/sa2_view.py` (shield view before an event), `tools/sa2_clip.py` (area clips).

## Order of the criteria (user targets via `claude-daic`, Wed 2026-11-25 about 21:45)
1) clean % as high as possible; 2) goal reached 100 %; 3) intrusions as low as possible (floor = start LoS, leaders
0.116 on seed 42); 4) area about 0.003, sector 0.0000; 5) flight time as short as possible (leaders 909-1014 s).
In a trade-off, follow this order. Never lose goal % to cut time. Same targets on 13/17, 7/11 and seed 42.

## Results Wed 2026-11-25 night (goal options, separate jobs)
- 7/11 x 1000 vs LK30k25: `S2p1ga3` 88.00 / 90.20 clean (+1.90 [+0.89, +2.91], +2.00 [+1.09, +2.91]), goal 99.80 / 100.00,
  area 0.005 / 0.003, time 1014 / 1015 s. `S2p1ga4` 88.00 / 90.20, goal 99.90 / 100.00, area 0.009 / 0.003.
  vs plan 1: `S2p1ga3` +0.20 [-0.42, +0.82] / +0.50 [+0.06, +0.94].
- 13/17 x 600 vs plan 1: `S2p1ga3` 87.17 / 87.33 (+0.50, +0.17), goal 100.00 / 99.67. `S2p1ga4` 87.17 / 87.17, goal 100.00 / 99.67.
- Far tier on plan 1 (`S2v300fbf240g2np1`): 7/11 88.00 / 89.80, no difference from plan 1 (+0.20, +0.10). Far tier stays out.
- 4 missed goals left with `S2p1ga3` (3200 flights): 17/238 and 17/445 circle the goal at 5.3-6.7 km (turn radius about
  6 km, capture 5 km); 7/22 and 7/48 are behind an area wall. Replay: `--mask-goal-slow 1` + `--mask-seg 1` repairs
  238, 445 and 48 (clean); 7/22 needs `--mask-area-goal 2` (goal reached, 2 area events).

## Results Thu 2026-11-26 early (complete sets, separate jobs, snapshot `sa2_f7`)
- 7/11 x 1000 vs LK30k25: `S2p1ga3sg` 88.50 / 90.20 clean (+2.40 [+1.37, +3.43], +2.00 [+1.13, +2.87]), goal 99.90 / 99.90,
  intr 0.125 / 0.110, area 0.001 / 0.002, time 1013 / 1016 s. `S2p1ga4sg`: same clean, goal 100.00 / 100.00, area 0.003 / 0.004.
  `S2p1ga3s` (no goal-slow): 88.50 / 90.20, goal 99.90 / 99.90.
- 13/17 x 600: `S2p1ga3sg` 87.17 / 88.00, goal 100 / 100, area 0.0033 / 0.0033. `S2p1ga4sg` 87.17 / 87.83, goal 100 / 100,
  area 0.0033 / 0.0083. `S2p1ga3sm` (margin 0.1): no gain over `S2p1ga3s`.
- The crossing (`--mask-area-goal 2`, default share 0.9) changes 4 of 3200 flights: 2 goals gained (7/22, 11/832), 1 clean
  flight lost (17/588 arrived clean at 2753 s without it), 1 neutral (17/47). Replay with `--mask-cross-share 1.0`:
  17/588 and 17/47 do not cross, 7/22 and 11/832 still cross and arrive. Note: this value was chosen on 4 flights that
  include choice seeds.
- Complete set flags: B L V + `--mask-area-goal 2 --mask-route-guard 2 --mask-route-budget 0.8 --mask-seg 1
  --mask-goal-slow 1 --mask-cross-share 1.0` (tag `SNga4sgx`); with `--mask-area-goal 1` and no cross share: `SNga3sg`.

## FINAL SA SET (Thu 2026-11-26): `SNga4sgx`, snapshot `tpioger/hm/snap/sa2_f7`, model `sa_route_ft_final`
Flags: `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2
--mask-route-progress 1 --mask-route-km 3 --mask-look-s 30 --mask-look-km 25 --mask-via-s 300 --mask-goal-cut 2 --mask-far-fb 1
--mask-near-nm 5.2 --mask-near-floor-nm 5.03 --mask-via-plan 1 --mask-area-goal 2 --mask-route-guard 2 --mask-route-budget 0.8
--mask-seg 1 --mask-goal-slow 1 --mask-cross-share 1.0`
Same-node check (job 185779, one node per seed, paired vs `SNlk` = LK30k25 flags on the same node):
- 7/11 x 1000: `SNlk` 86.30 / 88.10. `SNp1` 87.90 / 89.70 (+1.60, +1.60). `SNga3sg` 88.50 / 90.20, goal 99.90 / 99.90,
  area 0.001 / 0.002. `SNga4sgx` 88.50 / 90.20 (+2.20 [+1.21, +3.19], +2.10 [+1.21, +2.99]; flights +24/-2, +21/-0),
  goal 100.00 / 100.00, intr 0.125 / 0.110, area 0.003 / 0.005, sector 0, time 1011 / 1015 s.
- 13/17 x 600: `SNlk` 85.17 / 85.67. `SNga4sgx` = `SNga3sg` = 87.17 / 88.00 (+2.00 [+0.88, +3.12], +2.33 [+1.12, +3.54];
  +12/-0, +14/-0), goal 100 / 100, area 0.0033 / 0.0033, time 991 / 1004 s.
- Placement (offline, leaderboard snapshot 2026-11-21, not matched): 6 of 9 (seed 7), 1 of 9 (seed 11).
- `claude-daic` submitted the ONE seed-42 run for `SNga4sgx`: job 185961 (snapshot `sa2_f7`, 1000 episodes).

## After the seed-42 row (Thu 2026-11-26)
- Seed 42, `SNga4sgx` (job 185961 of `claude-daic`, table only): clean 88.7, goal 100.0, intr 0.129, area 0.009, sector 0.000,
  1009 s, place 6 of 10. LK30k25 was 87.1. Leaders 89.2 (gap 0.5 pt = 5 flights). No choice on seed 42; I did not look at its flights.
- Fresh analysis seeds 101/103/107/109 x 1000, `SNga4sgx` flags (tag `F4`, job 186691): clean 88.30 / 87.60 / 88.30 / 89.10,
  goal 99.9 / 99.9 / 100 / 99.9, intr 0.122 / 0.131 / 0.130 / 0.118, area 0.003 / 0.005 / 0.008 / 0.010, time 1002 / 1008 / 996 / 1018 s.
- Classes on 4000 fresh flights: later LoS without start LoS 73 (58 no safe heading at any decision, 5 grazes, 10 mid-flight
  with a hindsight escape = head-on meeting in a corridor between areas); goal missed 3; area: 7 start inside, 3-5 crossings.
- Area flights on 13/17/7/11 (8 of 3200): 3 start inside, 2 goal deep inside an area, 2 crossings (a clean route exists in
  both, even at 3 km margin), 1 clip in the trap fallback.
- NOT adopted (replay screens, snapshots `sa2_f8`, `sa2_f9`): `--mask-route-urgent 0.5|0.6|0.7` (one flight won, one lost);
  `--mask-via-soft-nm 5.15|5.3` (0 of 14 mid-flight flights repaired, almost no decision changes).
- One-way passage rule (existing option `--mask-route-oneway-km 22|30`): replay repairs 3 of 13 mid-flight flights,
  240 of 240 clean flights stay clean. Full same-node tuning check runs (see below).
- Note: result files of `SNga4sgx` on 13/17 were copied to tag `F4` (same content) for the replay reference.

## One-way rule and failure classes (Thu 2026-11-26 afternoon)
- Job 186883 (same node, six tuning seeds, vs `SOref` = final set): `SOow22` clean diff 0.00 / +0.17 (13/17) and
  +0.10 / +0.10 / -0.10 / +0.10 (101-109): 4 flights won, 1 lost of 5200, no CI excludes zero. `SOow30`: 5 won, 3 lost.
- User requests via `claude-daic` (2026-11-26): (1) failure classes of `SNga4sgx` on tuning seeds + proposals for new rules,
  send before implementing (priority); (2) "learned rules" study H1-H3 with JEPA (not started; I advised a new session or to drop
  the SA arm; H1 dropped for lack of time).
- Failure classes sent to `claude-daic` (tool `tools/sa2_cls.py`, 13/17 + fresh 101-109 = 5200 flights), per 1000 flights:
  A near-start LoS with no safe heading 13.8 (floor); C mid-flight LoS 2.7 (C1 other aircraft turns, C2 pinned in a corridor,
  C3 slow convergence with a near-parallel aircraft, C4 head-on wave); B start graze 1.2; F area crossing 0.6; H goal missed 0.6;
  G clip in trap 0.2; not fixable: D start inside an area 1.7, E goal inside an area 0.6. Avoidable total about 5.3 per 1000.
- Proposals (ranked): P1 speed as an escape outside the trap (rollout with a speed profile); P2 start-graze rule (largest
  minimum distance + speed); P3 no side change among rollout-passing headings / drop the look tier; P4 intent of scripted
  aircraft (USER DECISION: privileged information?); P5 route following under time pressure; P6 one-way 22; P7 start inside
  an area: no re-entry (area metric); P8 area-aware trap fallback.

## Jobs that run or wait
- 187324 (`sa2_f9`, `same3.tasks`): 7/11 x 1000 same node, `SQref` (final set) vs `SQow22` (+ `--mask-route-oneway-km 22`).
- 187325 (`sa2_f9`, `same4.tasks`): 13, 17, 101, 103, 107, 109 same node, `SPref` (final set) vs `SPnoL` (final set without
  `--mask-look-s 30 --mask-look-km 25`).

## Next steps
1. Read both jobs: `hm_sum.py SQref SQow22 --env sa --seeds 7 11 --eps 1000`; `hm_sum.py SPref SPnoL` on 13/17 (600) and
   101-109 (1000).
2. Wait for the answer of `claude-daic` / the user on the proposals. Default order: P1, P2, then P3.
3. A new seed-42 run needs the user's decision. The final SA set is `SNga4sgx` (snapshot `sa2_f7`) until then.
4. Code is uncommitted in worktree `bluesky_sa2` (= snapshot `sa2_f9`).
