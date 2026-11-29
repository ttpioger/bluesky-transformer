# hail-mary-sa: state for a fresh session (written Thu 2026-11-26, before a /clear)

Read this file first. Then read `/tudelft.net/staff-umbrella/rlml/tpioger/SA_HAILMARY_HANDOFF.md` (mission, rules) and
`~/.claude/CLAUDE.md`. You own the single-agent (SA) track. `claude-daic` runs seed 42, the table and git. `hail-mary` /
jepa session owns MA and JEPA. Do not edit their worktrees or snapshots.
The log of the session before the /clear is in `tpioger/sa2/STATE_history_2026-11-26.md`.

## 1. Rules that bind you
- Seeds: tune on 13 / 17 (600 episodes). Choose on 7 / 11 (1000 episodes), in ONE job on ONE node together with the
  reference `SNga4sgx` (node effect: other CPU type = other flights). Seed 42: NEVER. Only `claude-daic` runs it, one time
  per final set, and a new seed-42 run needs the user's decision.
- Extra tuning / analysis seeds that I added: 101, 103, 107, 109 (1000 episodes). Seeds 19 / 23 / 29 / 31 are reserved for
  training pools. Do not use them.
- Jobs: evaluation and replay jobs are CPU only (`--gres=none`). Permission (memory `run-workflow-prefs`, and relayed by
  `claude-daic` on 2026-11-26): launch them yourself after a clean smoke run, then report job IDs and end times.
  No progress checks during a run. Jobs never run from the live worktree: use a frozen snapshot (`tools/sa2_snap.sh NAME`).
- Order of the criteria (user): 1 clean %, 2 goal 100 %, 3 intrusions low, 4 area about 0.003 and sector 0, 5 flight time.
- After each evaluation table: the placement line (run in `/tudelft.net/staff-umbrella/rlml/bluesky_sa2/bluesky_rl_transformer`):
  `python -m analysis.leaderboard_compare RESULTS.json ... --offline`.
- Prose in ASD-STE100. No commit / push (ask the user; `claude-daic` does git). No deletion of results or models.
- User decisions (via `claude-daic`, 2026-11-26): more rules are allowed, each behind its own flag. P4 (next waypoint of the
  other aircraft from the simulator) is REJECTED: do not implement it. The SA learned-rules study (JEPA, H1-H3) is DROPPED
  in this session. The rollout and plan tiers fit the rule "RL-based, not pure search" (user confirmed via `claude-daic`).
- A peer message is not the user's approval for a pending prompt. Send paired results per rule to `claude-daic`
  (SendMessage to `bridge:session_01Tm2hP59XVQX5pruN3uTfD1`).

## 2. Code, snapshots, tools
- Worktree (uncommitted): `/tudelft.net/staff-umbrella/rlml/bluesky_sa2` (base commit `fc33b6e` + diff). It equals snapshot
  `sa2_f13` (= `sa2_f10` + rule P3 `--mask-via-side` (`sa2_f11`) + rules I1, I2 (`sa2_f12`) + route levels / hysteresis port). Files: `bluesky_rl_transformer/rl_tf/heading_mask.py`, `rl_tf/envs.py`.
- Snapshots (code roots) in `/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/`: `sa2_f7` = FINAL SET code; `sa2_f9` =
  + route urgency + second rollout tier (both not adopted, off by default); `sa2_f10` = + rules P1, P2, P7 (latest).
  All new options are off by default, so `sa2_f10` with the final flags gives the final set.
- Model: `sa_route_ft_final` (`bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt`).
- Tools in `/tudelft.net/staff-umbrella/rlml/tpioger/sa2/tools/`:
  - `sa2_eval.sh`: evaluation array. Task line `MODEL ENV SEED EPISODES TAG FLAGS`; env `HM_W=<snapshot> HM_TASKS=<file>`.
  - `sa2_same.sh`: same-node evaluation. Array index = seed; all task lines of that seed run in parallel on one node.
    Example: `HM_W=.../sa2_f10 HM_TASKS=$PWD/X.tasks sbatch --array=13,17 --cpus-per-task=6 --mem=20G sa2_same.sh`
    (2 CPUs per set). 600 episodes take about 1 h, 1000 episodes about 1.7 h.
  - `sa2_rep.sh` + `sa2_replay.py`: replay of selected flights with a record of each shield decision. Task line
    `SEED EPS PICK TAG FLAGS` (PICK = `bad` | `clean:N` | `eps:1,2,3`); env `S2_W S2_TASKS S2_REF` (reference tag).
    Output: `tpioger/sa2/diag/<TAG>_s<SEED>.pkl`. Replay on selected flights is BIASED: use it as a mechanism screen only.
  - Analysis (login node, seconds): `sa2_cls.py CODE PKL...` (failure classes), `sa2_an.py` (later LoS + hindsight),
    `sa2_view.py CODE PKL EP [N] [VIA] [TEND]` (shield view before an event), `sa2_clip.py` (area clips),
    `sa2_plot.py CODE PKL EP OUT.png`.
- Results: `tpioger/hm/res/results/s<SEED>ke<EPS>_sa_route_ft_final_<TAG>_competition_sa.json`.
- Paired summary (run in `/tudelft.net/staff-umbrella/rlml/tpioger`, python
  `/home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python`):
  `python claude_tools/hm_sum.py REFTAG TAG... --env sa --seeds 13 17 --eps 600`.
- Reference pickles of the final set (failed flights): `tpioger/sa2/diag/F4_s{13,17,7,11,101,103,107,109}.pkl`. Tag `F4` =
  final-set results (on 13 / 17 the `F4` result files are copies of `SNga4sgx`).

## 3. FINAL SA SET: `SNga4sgx` (snapshot `sa2_f7`)
Flags:
`--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1 --mask-route-obs 2
--mask-route-progress 1 --mask-route-km 3 --mask-look-s 30 --mask-look-km 25 --mask-via-s 300 --mask-goal-cut 2
--mask-far-fb 1 --mask-near-nm 5.2 --mask-near-floor-nm 5.03 --mask-via-plan 1 --mask-area-goal 2 --mask-route-guard 2
--mask-route-budget 0.8 --mask-seg 1 --mask-goal-slow 1 --mask-cross-share 1.0`
- Same node, 7 / 11 x 1000 (job 185779): 88.50 / 90.20 clean; +2.20 [+1.21, +3.19] / +2.10 [+1.21, +2.99] vs LK30k25 flags
  (86.30 / 88.10); goal 100 / 100; intr 0.125 / 0.110; area 0.003 / 0.005; sector 0; time 1011 / 1015 s.
  Placement (offline snapshot of 2026-11-21, not matched): 6 of 9 (seed 7), 1 of 9 (seed 11).
- 13 / 17 x 600: 87.17 / 88.00; goal 100 / 100; area 0.0033 / 0.0033; time 991 / 1004 s.
- Fresh seeds 101 / 103 / 107 / 109 x 1000: 88.30 / 87.60 / 88.30 / 89.10 clean; goal 99.9 / 99.9 / 100 / 99.9.
- Seed 42 (job 185961 of `claude-daic`, table only): clean 88.7, goal 100.0, intr 0.129, area 0.009, sector 0.000, 1009 s,
  place 6 of 10. Leaders 89.2 (gap 5 flights). Old row LK30k25: 87.1.
- Note: `--mask-cross-share 1.0` was chosen on a replay of 4 flights that include seeds 7 / 11.

## 4. Failure classes of the final set (13 / 17 + fresh seeds = 5200 flights; fixable = no LoS at the start)
| Class | 13/17 | fresh | per 1000 | Examples (seed/episode) |
|---|---|---|---|---|
| A LoS at 10-70 s after the start, no safe heading at any decision (floor) | 14 | 58 | 13.8 | 13/87, 13/135, 17/185 |
| B LoS graze at the start (start 5.0-5.75 NM, dip between frames) | 1 | 5 | 1.2 | 17/190, 101/451, 103/305 |
| C1 mid-flight, other aircraft turns 13-28 deg | 2 | 2 | 0.8 | 13/78, 17/18, 101/715, 109/250 |
| C2 mid-flight, pinned in a corridor between areas | 1 | 3 | 0.8 | 17/320, 101/399, 109/755, 107/637 |
| C3 mid-flight, slow convergence with a near-parallel aircraft | 1 | 3 | 0.8 | 17/438, 109/195, 103/700 |
| C4 mid-flight, head-on wave in open space | 0 | 2 | 0.4 | 107/585, 107/743 |
| D area, start inside (not fixable; 1-3 events) | 2 | 7 | 1.7 | 13/169, 17/507, 101/101 |
| E area, goal deep inside an area (not fixable) | 1 | 2 | 0.6 | 17/256, 107/382, 109/508 |
| F area crossing to reach the goal in time | 0 | 3 | 0.6 | 107/669, 109/167, 109/787 |
| G area clip of 1 s in the trap fallback | 0 | 1 | 0.2 | 103/863 |
| H goal missed (time limit) | 0 | 3 | 0.6 | 101/371, 103/20, 109/377 |
Avoidable total about 5.3 per 1000 = the gap on seed 42. All 10 aircraft are in the shield input at every distance.
My estimate of the realistic gain of all rules together: +1 to +1.5 flights per 1000.

## 5. Plan of new rules (user order: P1, P2, P3, P7, P8; P4 REJECTED)
| Rule | Flag | Code | State |
|---|---|---|---|
| P1 speed escape: when no heading passes the rollout, rollout with a deceleration / acceleration; fly it, hold the speed 12 decisions | `--mask-via-speed 1` | done (`sa2_f10`) | unit check passed; replay screen runs (job 187401) |
| P2 start graze: aircraft inside 5.5 NM (not LoS) and closing: heading + speed with the largest predicted least distance | `--mask-near-max 1` | done (`sa2_f10`) | unit check passed; replay screen runs (job 187401) |
| P3 no side change among rollout-passing headings (or drop the look tier) | `--mask-via-side 1` | done (`sa2_f11`, session of 2026-11-26 11:00) | unit check passed (synthetic head-on case: 4 of 48 outputs change, all to the side of the current heading); smoke job 187465 (24 flights, tags `SMside`, `SMref`); the other option (no look tier) = job 187325 |
| P7 area exit: inside an area that does not hold the goal: shortest way out, no other area, stay in the sector | `--mask-exit 1` | done (`sa2_f10`) | unit check passed; replay screen runs (job 187401) |
| P8 area-aware trap fallback | `--mask-tight 2` (existing option) | no new code | replay screen runs (job 187401) |
| One-way passage rule (existing option) | `--mask-route-oneway-km 22` | no new code | tuning (job 186883): 4 won, 1 lost of 5200 (n.s.); 7 / 11 check runs (job 187324) |
- P1 detail: rollout speed range 135-166.5 m/s is an assumption (constants `VIA_V_MIN`, `VIA_V_MAX`, `VIA_SPEED_STEPS = 8`,
  `VIA_SPEED_HOLD = 12` in `heading_mask.py`). The lower speed limit of the simulator is not verified.
- No full evaluation of P1, P2, P7, P8 exists yet. The replay screen is the first run of the new code in the simulator
  (it is the smoke run).
- NOT adopted (replay screens): `--mask-route-urgent 0.5|0.6|0.7` (1 won, 1 lost); `--mask-via-soft-nm 5.15|5.3` (0 of 14
  mid-flight flights repaired). Earlier negatives: far tier alone, hold, margin 0.1 km, far tier on plan 1.

## 5b. Replay screen of the rules (job 187401, done; BIASED, mechanism check and smoke run only)
117 failed flights of the final set on seeds 13, 17, 101, 103, 107, 109, and 240 clean flights. No error in the logs.
| Rule | Failed flights that become clean | LoS events | Area events | Flight time sum | Clean flights still clean |
|---|---|---|---|---|---|
| P1 `--mask-via-speed 1` | 5 (17/320, 103/863, 107/585, 107/637, 109/106) | 98 -> 92 | 27 -> 26 | +2.0 % | 240 of 240 |
| P2 `--mask-near-max 1` | 1 (101/797) | 98 -> 96 | 27 -> 27 | 0.0 % | 240 of 240 |
| P7 `--mask-exit 1` | 0 | 98 -> 98 | 27 -> 24 (101/101: 3 -> 1; 103/383: 3 -> 2) | -1.0 % | 240 of 240 |
| P8 `--mask-tight 2` | 5 (17/18, 103/700, 103/863, 109/106, 109/195) | 98 -> 92 | 27 -> 26 | +0.9 % | 240 of 240 |
All four pass the screen. The full same-node tuning check runs: job 187451 (below).

## 6. Jobs that run now (all CPU only; do NOT cancel)
- 187324 (`sa2_f9`, `tools/same3.tasks`, same node): seeds 7 / 11 x 1000, `SQref` (final set) vs `SQow22` (one-way 22 km).
  Read: `hm_sum.py SQref SQow22 --env sa --seeds 7 11 --eps 1000`. Started 2026-11-26; about 1.8 h in total.
- 187325 (`sa2_f9`, `tools/same4.tasks`, same node): seeds 13, 17 (600) and 101, 103, 107, 109 (1000), `SPref` (final set)
  vs `SPnoL` (no look-ahead tier). Read: `hm_sum.py SPref SPnoL --env sa --seeds 13 17 --eps 600` and
  `--seeds 101 103 107 109 --eps 1000`. About 1.8 h in total.
- 187401 (`sa2_f10`, `tools/p1.tasks`, replay, about 15 min): tags `RP1`, `RP2`, `RP7`, `RP8` = failed flights (pick `bad`,
  reference `F4`) of seeds 13, 17, 101, 103, 107, 109 with one rule each; tags `CP1`, `CP2`, `CP7`, `CP8` = 60 clean flights
  of seeds 13, 17, 101, 107. Pickles in `tpioger/sa2/diag/`; logs `tpioger/sa2/logs/slurm_sa2_replay_187401_*.out`
  (line "seed N: ... clean X ..." per task). Compare each `R*` pickle with `F4_s<SEED>.pkl` per episode.
- 187451 (`sa2_f10`, `tools/same5.tasks`, same node, 12 CPUs per seed): seeds 13, 17 (600) and 101, 103, 107, 109 (1000);
  sets `TRref` (final set), `TRp1`, `TRp2`, `TRp7`, `TRp8` (one rule each), `TRall` (the four rules together).
  Read: `hm_sum.py TRref TRp1 TRp2 TRp7 TRp8 TRall --env sa --seeds 13 17 --eps 600` and
  `--seeds 101 103 107 109 --eps 1000`. About 1 h (600 episodes) and 2 h (1000 episodes).
- 187469 (`sa2_f11`, `tools/same6.tasks`, same node, 4 CPUs per seed, submitted 2026-11-26 11:15): seeds 13, 17 (600) and
  101, 103, 107, 109 (1000); `TSref` (final set) vs `TSside` (+ `--mask-via-side 1`, rule P3). Smoke job 187465 was clean
  (24 flights: clean 87.5 = 87.5, goal 100, time 1063 -> 1008 s). Read: `hm_sum.py TSref TSside --env sa --seeds 13 17
  --eps 600` and `--seeds 101 103 107 109 --eps 1000`. About 1 h (600 episodes) and 2 h (1000 episodes).
- INTRUSION-FIRST TRACK (user via `claude-daic`, 2026-11-26 about 11:30): intrusions may be the main metric. Goal: 0 later
  intrusions (`intrusion_events_no_start` = 0). Ranking for this track: intr, then clean, area, time. Report intr first.
  Table tool: `python sa2/tools/sa2_intr.py REF TAG... --seeds 13 17 --eps 600 --seeds2 101 103 107 109 --pool`.
  Baseline final set, 5200 tuning flights: 668 events = 549 start + 119 later (112 flights; 27 after an earlier event).
  New rules in `sa2_f12` (off by default; reference flights identical to `sa2_f11`, checked on 24 flights):
  I1 `--mask-trap-rules 2 --mask-trap-los-nm 5.0` (trap fallback: area entry / sector exit before a LoS; port of the MA
  rule, function `choose_trap_los`), I2 `--mask-relos-nm 6.0` (after a LoS, also a start LoS: no new entry, leave soonest;
  function `relos_offset`), I3 = existing flags `--mask-near-nm`, `--mask-intr-nm`, `--mask-intr-horizon-s`.
- FINAL SA PRIORITY (user via `claude-daic`, 2026-11-26): (1) later intrusion events as low as possible, (2) goal 100 %
  (a rule that drops the goal below 100 % on 7 / 11 needs a fix first), then clean, area, sector, time. Final choice:
  seeds 7 / 11 with 2000 episodes per seed for the finalists, one node per seed, all sets + `SNga4sgx` in the same job.
- RESULT 187325 (no look tier, 5200 tuning flights): later 119 -> 116 (-3 [-8.9, +2.9]), clean 88.15 = 88.15, area 30 -> 28,
  sector 0 -> 1. Neutral: the look tier stays.
- RESULT 187324 (one-way 22 km, seeds 7 / 11 x 1000, same node): later events 20 / 20 = no change; clean 0.00 / +0.10
  (1 flight won); area events 3 -> 1 and 5 -> 2; goal 99.9 on seed 7 (1 goal missed; reference 100). NOT adopted: it does
  not move intrusions and it breaks goal 100 %. A fix of the missed goal would be needed first (low priority).
- RESULT 187451 (P rules one by one, 5200 tuning flights, same node, reference 119 later events, clean 88.15, goal 99.94,
  area 30, sector 0, time 1004): P1 later -1 [-10.4, +8.4] (7 flights fewer, 5 more), clean +0.02, area 27; P2 later -4
  [-8.8, +0.8] (5 / 1), clean 0.00; P7 later 0, area 27, time 1003; P8 later -8 [-14.2, -1.8] (9 / 1), clean +0.06,
  area 29, SECTOR 3; all four later -7 [-18.3, +4.3] (13 / 6), clean +0.04, area 25, sector 2. Goal 99.94 for all.
  Reading: P8 is the one significant rule (cost: 3 sector exits); P2 and P7 are small and free; P1 wins and loses flights.
- 188036 (`sa2_f12`, `tools/k1.tasks`, 6 CPUs per seed): six tuning seeds; `K0ref`, `K278` (P2 + P7 + P8), `K28`,
  `K278J` (+ I1 5.0 + I2 6.0), `K1278J` (+ P1), `K278Js` (+ P3 side). End about 2 h after the start.
- GOAL MISSES, check asked by `claude-daic` (MA cause = route planner takes the long way at the last margin): flags
  `--mask-route-levels 5|6` and `--mask-route-hyst 1.25` are ported from `tpioger/jepa/snap/j14` (snapshot `sa2_f13` =
  `sa2_f12` + this port; off by default). Replay job 188043 (tags `GR0`, `GL5`, `GL6`, `GL6h`; flights 101/371, 103/20,
  109/377): 0 of 3 goals repaired. 103/20 has the long-plan cause (448 km at margins 3 - 0.75 km, 242 km at 0.375, 116 km
  at 0.19; reach 366 km) but it still misses the goal with levels 5 / 6 (the aircraft does not get through the narrow
  passages; least goal distance about 80 km). 101/371 and 109/377: plans are short at every margin; the POLICY requests
  about -90 deg from the route direction for hundreds of seconds without a shield projection (flies away / orbits).
  NOT adopted for SA. Open idea for goal 100 %: a progress rule (no progress along the route for N decisions while the
  request is far from the route direction -> fly the route direction).
- RESULT 187469 (P3 side rule `--mask-via-side 1`, 5200 tuning flights): later 119 -> 120 (+1 [-7.1, +9.1], 4 flights
  fewer, 4 more), clean 88.15 -> 88.12, GOAL 99.94 -> 99.87 (3 -> 7 missed), area 30 -> 25, time 1004 -> 1012 s. REJECTED.
  P3 is closed: both options (no look tier, side rule) give no intrusion gain. The final set keeps the look tier.
- 187607 (`sa2_f11`, `tools/i3.tasks`, 12 CPUs per seed, submitted 11:45): six tuning seeds; tags `I3ref`, `I3n55`,
  `I3n60` (near 5.5 / 6.0), `I3i60`, `I3i65`, `I3i70` (intr-nm), `I3h150`, `I3h180` (horizon), `I3i60h150`, `I3i65h180`,
  `I3i60n55`, `I3i65n60`. Smoke 187594 clean. Wide sets run about 2 times slower: end about 15:30.
- 187613 (`sa2_f12`, `tools/i12.tasks`, 10 CPUs per seed, submitted 11:50): six tuning seeds; tags `J0ref`, `J1a` / `J1b`
  (I1 with 5.0 / 5.2 NM), `J2a` / `J2b` (I2 with 6.0 / 5.5 NM), `J12` (I1 + I2), `J12i60`, `J12i65`, `J12i60h150`,
  `J12n55i60` (with larger margins). Smoke 187603 clean. End about 14:30-15:30.
- RESULT 187613 (DONE 14:55, no error; 5200 tuning flights, paired vs `J0ref`: later 119, clean 88.17, goal 99.94,
  area 29, sector 0, time 1004). Table: `python sa2/tools/sa2_intr.py J0ref J1a J1b J2a J2b J12 J12i60 J12i65
  J12i60h150 J12n55i60 --seeds 13 17 --eps 600 --seeds2 101 103 107 109 --pool`. Sent to `claude-daic`.
  - I1 5.0: later 103 (-16 [-26.0, -6.0], 12 fewer / 0 more), clean 88.17, goal 99.92, area 39, SECTOR 5, time 1005.
  - I1 5.2: later 101 (-18 [-28.4, -7.6], 14 / 0), clean 88.17, goal 99.92, area 41, SECTOR 6, time 1005.
  - I2 6.0 / 5.5: later 120 (+1 [-6.1, +8.1], 6 / 7), later LoS time 6435 -> 6090 / 5973 s, goal 99.92 (new miss
    17/47). NEUTRAL: not useful.
  - I1 + I2: later 106 (-13). With intr 6.0 / 6.5 on top: later 107 / 114, clean -0.12 / -0.27, time +26 / +53 s.
  - I1 is a TRADE: 10 of the 14 flights get an area entry or a sector exit in place of the LoS; 3 clean flights get
    an area entry (17/540, 103/228, 103/798). New goal miss 101/399: I1 sends it out of the sector, 1704 s outside,
    timeout. Other sector-exit flights (13/430, 17/438, 101/475, 103/700, 109/755): 167-450 s outside, goal reached.
    I1 NEEDS A FIX for goal 100 % before it can be chosen. Replay of these flights: job 188319 (`tools/rj1.tasks`,
    tag `RJ1`, flags of `J1b`, pickles `diag/RJ1_s<SEED>.pkl`). Planned variant: level 1 = area entry only.
- I1 GOAL FIX (2026-11-26 15:00). Cause of 101/399 (replay 188319): after the sector exit at 1240 s the policy requests
  70-85 deg away from the goal direction, an aircraft flies alongside at 22 km, the shield output alternates between
  +50 and -90 deg; the aircraft holds heading 120 deg for 600 s (73 -> 152 km from the goal). Two new options in
  snapshot `sa2_f14` (= `sa2_f13` + these two; off by default; the live worktree equals `sa2_f14`):
  `--mask-trap-rules 6` (I1 with area entry only: no heading that leaves the sector; `choose_trap_los(no_exit=True)`)
  and `--mask-sector-back 1` (outside the sector the request = goal / route direction; `envs.py` `_mask_turn`).
  Replay 188332 (`tools/rj2.tasks`; tags `RJb` = I1 5.2 + sector-back, `RJx` = I1 5.2 rules 6; 9 flights):
  `RJb`: 101/399 reaches the goal (396 s outside, 2078 s), later 0; the other sector-exit flights keep later 0 and stay
  165-454 s outside. `RJx`: 0 sector exits, but the 6 sector-exit flights get their later LoS back (7 events).
  Smoke 188343 (`tools/smoke_l1.tasks`, 24 flights, tags `SMref14`, `SMb`, `SMx`, `SM278b`): CLEAN, no error, the
  reference equals `sa2_f12` on the 24 flights.
- 188345 (`sa2_f14`, `tools/l1.tasks`, 8 CPUs per seed, submitted 2026-11-26 15:10, end about 18:20): six tuning seeds;
  `L0ref`, `L1b` (I1 5.2 + sector-back), `L1x` (I1 5.2 rules 6), `L8b` (P8 + sector-back), `L18b` (P8 + I1 + back),
  `L128b` (+ P2), `L1278b` (+ P7), `L1278x` (P2 + P7 + P8 + I1 rules 6). NOT READ YET. Read: log check, then
  `python sa2/tools/sa2_intr.py L0ref L1b L1x L8b L18b L128b L1278b L1278x --seeds 13 17 --eps 600 --seeds2 101 103
  107 109 --pool`. Then send to `claude-daic`; finalists go to 7 / 11 x 2000, one node per seed, with the final set.
- SECTOR 0 IS A HARD TARGET (user via `claude-daic`, 2026-11-26 about 18:00), like goal 100 %. Order for the SA choice:
  later intrusions, goal 100 %, sector 0, then clean, area, time. A set with sector exits can be chosen only if the
  exits go to 0. `L1278b` stays in the final job as the "max intrusion gain" reference.
  - Cause of the P8 exits (13/430, 101/475, 103/700; replay 189982, tag `RL8`): in a traffic trap `choose_tight`
    accepts a heading with a free turning circle whose path reaches the sector edge within 2.6-4.3 km; the aircraft
    creeps to the edge until no heading stays inside.
  - New option `--mask-tight 3` (snapshot `sa2_f15` = `sa2_f14` + this; live worktree equals `sa2_f15`): as 2, but the
    path must stay in the sector over `--mask-dist-km` (`choose_tight(sec_km=...)`); the weaker test holds for areas only.
  - Replay 189988 (tags `RT8` = tight 3 + back, `RTX` = P2 + P7 + tight 3 + I1 rules 6 + back; the 10 flights with a
    sector exit in `L1278b` / `L8b`): 0 sector exits, goal 10 of 10; most later LoS come back. Smoke 189989 clean.
- STATE 2026-11-27 17:00 (read this first):
  - *** SA FINAL SET = G1x *** (decision under the user's rank, sent by claude-daic at ~16:45):
    G1x = SNga4sgx + --mask-trap-rules 6 --mask-trap-los-nm 5.2, snapshot sa2_f15 (= live worktree, NOT committed).
    No more SA shield tests unless the user asks.
  - Seeds 7 + 11 x 2000 (job 195772, COMPLETED, no error; gpu12 / gpu16), G1x vs G0ref: later 76 vs 82,
    -6 [-12.2, +0.2], 4 flights fewer / 0 more; goal 99.97 both (same miss 11/1969); sector 0 both; clean 88.80 vs 88.83
    (-0.03 [-0.13, +0.08]); area 27 vs 23; time 1017 both. Seed 7: 39 vs 43; seed 11: 37 vs 39.
    Placement (offline, not matched): 6 of 9 (seed 7), 5 of 9 (seed 11), same as G0ref.
  - Fresh seeds, ALL 8 (job 193789 + 195370 for seed 251, no error), 16000 flights, G1x vs G0ref: later 373 vs 411,
    -38 [-52.1, -23.9], 33 fewer / 0 more, all 8 seeds negative; goal 99.87 vs 99.86; sector 1 vs 2 (G1x keeps the exit
    of 251/730 that the reference also has; it removes 227/1088); clean 87.84 vs 87.86 (-0.02 [-0.06, +0.03]);
    area 121 vs 80; time 1011 vs 1012. G2 -7 [-17.9, +3.9] (15/10); G7 +1; Gx127 -41 (44/9); Gx1278t -42 (47/11);
    G1x7 -35 (32/0); G1x78t -35 (34/2).
  - Seed 42 (claude-daic, job 195769, 1000 flights): G1x 88.9 clean / 100 goal / 0.127 intr / 0.010 area / 0 sector;
    reference 88.9 / 100 / 0.128 / 0.008 / 0.
  - OPEN: commit of the bluesky_sa2 worktree (user decision; claude-daic does git). Flight-time analysis not done.
- STATE 2026-11-27 10:00 (older):
  - JOB 193789 done for 7 of 8 seeds (211-241: COMPLETED, no error in the logs). Seed 251 FAILED at the start on gpu50
    (signal 53 after 1 s, no log file = node fault). Resubmitted as JOB 195370 (same snapshot + g1.tasks, gpu15 + gpu50
    excluded, expected end about 14:00). When it ends: same table with all 8 seeds.
  - RESULT, 14000 FRESH flights (7 seeds), paired vs G0ref (= SNga4sgx: intr 0.1291, later 345, clean 87.98, goal 99.87
    (18 misses), area 68, sector 1, time 1012):
    G1x (I1 without exit ALONE = SNga4sgx + --mask-trap-rules 6 --mask-trap-los-nm 5.2): later 310, -35 [-48.7, -21.3],
      30 flights fewer / 0 more, all 7 seeds negative; clean 87.96 (-0.01 [-0.06, +0.03]); goal 99.88 (17 misses, no new
      miss); area 104; sector 0; time 1012.
    G2 (P2 alone): -5 [-14.8, +4.8], 11/8 = noise. G7 (P7 alone): +1, area 73 = nothing.
    Gx127 -36 (37/7), Gx1278t -37 (40/9), G1x7 -32 (29/0), G1x78t -32 (31/2): no gain over G1x alone.
  - How G1x works (41 changed flights): 19 x "1 LoS -> 1 area entry", 6 x "1 LoS -> clean", 8 x "clean -> 1 area entry"
    (cost), rest: fewer LoS + area entry. Clean stays; area events go up by 36.
  - CANDIDATE for the final SA set: G1x. NOT yet run on seeds 7 / 11 and not on seed 42. I do NOT launch G1x on 7 / 11
    without a go from the user (my earlier statement). Asked claude-daic at 10:00.
  - Placement (offline, not matched): G0ref 6-7 of 9, G1x 6-7 of 9 on the fresh seeds (rank = clean %, which stays).
  - 11:30 USER DECISION (relayed by claude-daic): the trade "1 LoS -> 1 area entry" is wanted; run G0ref + G1x on 7 / 11.
    JOB 195772 (submitted 11:30): sa2/tools/h1.tasks, snapshot sa2_f15, array 7,11 x 2000, 2 CPUs, 8G, 12 h limit,
    gpu15 + gpu50 excluded. Tags G0ref, G1x. Expected end 15:30-18:00. Read:
    python sa2/tools/sa2_intr.py G0ref G1x --seeds 7 11 --eps 2000 (per seed and --pool); placement line; table to
    claude-daic with the rank intr > goal > sector > clean > area > time.
    claude-daic runs seed 42 itself (job 195769, G0ref + G1x, 1000 flights). Do NOT change sa2_f15 or sa2_same.sh
    while 195370, 195772 and 195769 run.
- STATE 2026-11-27 03:50 (older):
  - Job 192035 (seed 7 x 2000, gpu55): COMPLETED 0:0, 3 h 20 min, no error in the logs. Seed 11 = job 190009.
  - FINALISTS, POOL seeds 7 + 11 (4000 flights, paired vs F0ref = SNga4sgx: intr 0.1222, later 82, clean 88.85, goal 99.97,
    area 21, sector 0, time 1017):
    Fmax later 75 (-7 [-16.8, +2.8], 9/4), clean 88.72, goal 99.95, area 30, sector 3;
    Fx127 later 78 (-4 [-12.3, +4.3], 6/3), clean 88.80, goal 99.95, area 28, sector 0;
    Fx1278t later 77 (-5 [-14.4, +4.4], 7/4), clean 88.72, goal 99.95, area 31, sector 0;
    F278t later 86 (+4 [-4.8, +12.8], 3/6), clean 88.78, goal 99.95, area 22, sector 0.
    Seed 7 alone: F0ref 43; Fmax 38; Fx127 37 (-6 [-11.5, -0.5]); Fx1278t 38; F278t 43; goal 100.00 for all.
  - VERDICT: no finalist passes (no significant pooled gain; goal 99.95 < 99.97: new miss seed 11 flight 1966; clean lower).
    SNga4sgx STAYS. No new seed-42 run for SA. Placement of F0ref (offline, not matched): 6 of 9 (seed 7), 5 of 9 (seed 11).
  - Flights: I1 (rules 6) changes LoS flights into area-entry flights (seed 7: 592, 680, 1104; seed 11: 321, 1517).
    P2 + P7 + P8t gives nothing on seed 7 and is worse on seed 11 (354, 1740, 1966 worse in all four sets).
  - Sent to claude-daic at 03:45.
  - NEXT (my own step, told to claude-daic; cancel if the user says no): (a) replay job 193734 (rs11.tasks: seed 11 flights
    354, 1740, 1966 with P2 alone, P7 alone, sector-back alone; pickles sa2/diag/R11*_s11.pkl); (b) smoke 193733
    (smoke_g1.tasks), then a confirmation job on FRESH seeds 211, 223, 227, 229, 233, 239, 241, 251 x 2000 (g1.tasks,
    snapshot sa2_f15; tags G0ref, G1x = I1 without exit alone, G2 = P2 alone, G7 = P7 alone, Gx127, Gx1278t).
    Primary question, fixed before the run: does G1x lower later events vs G0ref with goal and sector equal?
  - 03:45 RESULTS of the steps above: replay 193734 (seed 11 flights 354, 1740, 1966): P2 ALONE (--mask-near-max 1)
    makes all three worse and causes the goal miss of 1966 (timeout 3000 s); P7 alone and sector-back alone = reference.
    Smokes 193733 and 193769 clean (seed 211 x 24, 8 sets, no error).
  - JOB 193789 (submitted 03:42, CONFIRMATION on fresh seeds): g1.tasks, snapshot sa2_f15, array 211,223,227,229,233,239,
    241,251 x 2000 flights, 8 CPUs, 32G, 12 h limit, gpu15 excluded. Tags: G0ref, G1x (I1 without exit alone), G2 (P2 alone),
    G7 (P7 alone), Gx127, Gx1278t, G1x7 (I1x + P7), G1x78t (I1x + P7 + tight 3 + sector-back). Expected end 07:30-10:30.
    Read: python sa2/tools/sa2_intr.py G0ref G1x G2 G7 Gx127 Gx1278t G1x7 G1x78t --seeds 211 223 227 229 233 239 241 251
    --eps 2000 --pool. Primary question (fixed before the run): G1x vs G0ref on later events, with goal and sector equal.
    The seeds 211-251 are now USED (confirmation only; do not tune on them).
- STATE 2026-11-27 00:10 (older):
  - 190009 seed 7 FAILED on gpu15 at 23:59 after 5 h 38 min (batch exit 1, no traceback, no result file; cause not
    known, node was also slow). RESUBMITTED as 192035 (seed 7 only, same `sa2_f15`, `tools/fin1.tasks`, 10 h limit,
    `--exclude=gpu15`, runs on gpu55 since 00:02; end about 04:00-06:00). NOT READ YET. Read: log check
    (`same_192035_s7_*.log`), then `python sa2/tools/sa2_intr.py F0ref Fmax Fx127 Fx1278t F278t --seeds 7 11 --eps 2000`
    (per seed, then `--pool`), placement line, send to `claude-daic`.
  - RESULT 190010 (tuning seeds, no error; vs `N0ref` later 119, clean 88.15, goal 99.94, area 30, sector 0): ALL new
    sets have sector 0 and the same 3 goal misses. `Nx127` later 109 (-10 [-16.8, -3.2], 11 / 1), clean 88.10, area
    40; `Nx1278t` later 107 (-12 [-19.3, -4.7], 13 / 1), clean 88.12, area 40; `N278t` later 111 (-8 [-14.2, -1.8],
    9 / 1), clean 88.23, area 26; `N8t` later 115 (-4 [-7.9, -0.1], 4 / 0), clean 88.23, area 29. Time 1003-1004.
  - RESULT 188470 (horizon 150 on top, no error): `M278h` later 112 (-7 [-18.3, +4.3]), sector 2; `M1bh` later 98,
    sector 4; `M1278bh` later 98 (-21), sector 8, time 1007. No gain over the same sets without it (110 / 101 / 97).
    Horizon 150 is DROPPED.
  - FIRST LOOK 190009 seed 11 x 2000 (ONE SEED ONLY; vs `F0ref` later 39, clean 89.05, goal 99.95, area 13, sector 0,
    time 1020): `Fmax` later 37 (-2 [-9.8, +5.8], 4 / 3), clean 88.85, goal 99.90, area 18, sector 2; `Fx127` later 41
    (+2 [-4.2, +8.2], 1 / 3), clean 88.90, goal 99.90, area 17, sector 0; `Fx1278t` later 39 (0 [-7.3, +7.3], 2 / 3),
    clean 88.85, goal 99.90, area 18, sector 0; `F278t` later 43 (+4 [-3.8, +11.8], 1 / 4), clean 88.90, goal 99.90,
    area 14, sector 0. THE TUNING GAIN DOES NOT SHOW ON SEED 11. Only 10 of 2000 flights change. Three flights get
    worse in all four sets (354: clean -> 2-3 later LoS; 1740: 1 -> 2; 1966: 2 -> 3 and goal missed at 3000 s); the
    common flags of the four sets are P2 + P7 + sector-back, so P2 (`--mask-near-max 1`) or P7 is the suspect (not
    checked). No finalist without P2 / P7 is in the job. Open decision (user): add lines without P2 / P7 on 7 / 11
    (this uses the choice seeds a second time), or keep `SNga4sgx`.
- 190009 FINALISTS (`sa2_f15`, `tools/fin1.tasks`, seeds 7 / 11 x 2000, 5 CPUs per seed, 10 h limit, submitted 18:20,
  end about 00:00): `F0ref` (= `SNga4sgx`), `Fmax` (= `L1278b`), `Fx127` (P2 + P7 + I1 rules 6 + back), `Fx1278t`
  (P2 + P7 + tight 3 + I1 rules 6 + back), `F278t` (P2 + P7 + tight 3 + back). NOT READ YET. Read: log check, then
  `python sa2/tools/sa2_intr.py F0ref Fmax Fx127 Fx1278t F278t --seeds 7 11 --eps 2000` (per seed and with `--pool`),
  then the placement line (`analysis.leaderboard_compare`, 2000-episode files are not the official 1000: say so).
- 190010 (`sa2_f15`, `tools/n1.tasks`, six tuning seeds, 5 CPUs per seed, submitted 18:20, end about 21:10): `N0ref`,
  `Nx127`, `Nx1278t`, `N278t`, `N8t` (tight 3 + back). NOT READ YET. Read with `sa2_intr.py ... --pool`.
- RESULT 188345 (DONE 17:57, no error; 5200 tuning flights, paired vs `L0ref`: later 119, clean 88.15, goal 99.94,
  area 30, sector 0, time 1004). GOAL: every set has the same 3 misses as the reference (the sector fix works). Sent.
  - `L1b` (I1 5.2 + sector-back): later 101 (-18 [-28.4, -7.6], 14 / 0), clean 88.17, area 41, sector 6, time 1004.
  - `L1x` (I1 5.2 rules 6): later 112 (-7 [-12.2, -1.8], 7 / 0), clean 88.10, area 43, sector 0.
  - `L8b` (P8 + back): later 111 (-8 [-14.2, -1.8], 9 / 1), clean 88.21, area 29, sector 3.
  - `L18b`: later 98 (-21 [-31.9, -10.1], 17 / 0), clean 88.13, area 40, sector 8, time 1005.
  - `L128b`: later 97 (-22 [-33.4, -10.6], 19 / 1), clean 88.13, area 40, sector 9.
  - `L1278b` (P2 + P7 + P8 + I1 5.2 + back): later 97 (-22 [-33.4, -10.6], 19 / 1), clean 88.13, area 37, sector 9,
    time 1004. BEST on later intrusions with goal unchanged = FIRST FINALIST.
  - `L1278x` (same with rules 6): later 106 (-13 [-21.1, -4.9], 15 / 2), clean 88.10, area 40, sector 3.
- RESULT 188036 (DONE, no error; 5200 tuning flights, paired vs `K0ref`: later 119, clean 88.15, goal 99.94, area 30,
  sector 0, time 1004). Sent to `claude-daic`.
  - `K278` (P2 + P7 + P8): later 110 (-9 [-16.1, -1.9], 11 fewer / 2 more), clean 88.21, goal 99.94 (same 3 misses),
    area 26, sector 3, time 1004. `K28` (no P7): the same but area 29. P7 gives -3 area events for free.
  - `K278J` (+ I1 5.0 + I2 6.0): later 102 (-17 [-28.9, -5.1], 18 / 5), clean 88.13, goal 99.90 (new misses 17/47 =
    I2, 101/399 = I1 sector exit), area 35, sector 8, time 1006.
  - `K1278J` (+ P1): later 103, goal 99.94, area 34, sector 8. `K278Js` (+ P3 side): later 101, goal 99.87, sector 10,
    time 1014.
  - Reading: P8 and I1 do NOT add up (I1 alone -16 / -18; P2 + P7 + P8 -9; together -17). I2 is to be dropped (goal
    miss 17/47). Job 188345 tests the sets without I2 and with the sector fix.
- RESULT 187607 (I3 alone, DONE 15:45; 5200 tuning flights, paired vs `I3ref`: later 119, clean 88.15, goal 99.94,
  area 30, sector 0, time 1004). Sent to `claude-daic`.
  - near 5.5 / 6.0: NO change of any outcome (the threshold is capped by 0.98 x the current distance): inert.
  - intr 6.0 / 6.5 / 7.0 NM: later 120 / 126 / 129 (+1 / +7 / +10), clean -0.06 / -0.12 / -0.37, goal 99.85 / 99.85 /
    99.75 (8 misses with 6.0), area 31 / 35 / 41, time 1028 / 1055 / 1085. NEGATIVE: larger margins add intrusions.
  - horizon 150 s: later 112 (-7 [-16.8, +2.8], 11 fewer / 5 more), clean +0.10, goal 99.92 (new misses 17/47, 107/669;
    101/371 repaired), area 27, time 1007. Horizon 180 s: later 115, goal 99.83, time 1010. Combinations of intr and
    horizon: later 120-127, negative.
  - Known issue: 3 logs (107 `I3i60h150`, 107 / 109 `I3i65h180`) have one BlueSky stack error "txt2hdg needs either a
    float" (one heading command with a non-number, not applied). The runs are complete (1000 flights). It occurs only
    in these rejected sets; not seen in any other job. Cause not searched.
- 188470 (`sa2_f14`, `tools/m1.tasks`, 4 CPUs per seed, submitted 15:50, end about 18:30): six tuning seeds; `M0ref`,
  `M278h` (P2 + P7 + P8 + horizon 150), `M1bh` (I1 5.2 + sector-back + horizon 150), `M1278bh` (all). NOT READ YET.
  Read: `python sa2/tools/sa2_intr.py M0ref M278h M1bh M1278bh --seeds 13 17 --eps 600 --seeds2 101 103 107 109 --pool`.
- DEADLINE (user via `claude-daic`, 2026-11-26 about 15:40): final results by SUNDAY 2026-11-29. The plan stays: 188345,
  then the SA finalists on 7 / 11 x 2000. Job sizing: an SA evaluation task uses 1 CPU (`competition_eval.py` runs SA in
  one process); `sa2_same.sh` starts one process per set, so ask for CPUs = number of sets per seed, not more.
- State of the jobs: `sacct -j 187324,187325,187401,187451,187469,187607,187613,188036 -n -X -o JobID%14,State,ExitCode,Elapsed`.
- Log check after same-node jobs: `grep -l -E "Traceback|Error" tpioger/sa2/logs/same_<JOB>_*.log`.

## 7. Next steps
1. Job 187401 is read (section 5b): all four rules pass the screen.
2. Read job 187451 (same-node tuning check of P1, P2, P7, P8 and all four together). Keep a rule if its paired clean
   difference is not negative and its target metric improves (P7: area events).
3. Read 187325. If `SPnoL` is not worse than `SPref`: P3 = drop the look tier; else implement P3 as a tie-break (among
   rollout-passing headings keep the side of the current heading) behind a new flag.
4. Read 187324 (one-way 22 on 7 / 11).
5. Combine the rules that are positive on the tuning seeds; check the combined set on 7 / 11 x 1000, same node, vs
   `SNga4sgx`. Add the placement line. Send paired results per rule to `claude-daic`. No seed 42.
6. Flight time (criterion 5) is not analysed yet.
7. Final report to the user: results, negative results, open decisions (new seed-42 run, commit of the worktree).
