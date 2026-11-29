# Handoff of the JEPA / MA session, 2026-11-26 10:55 (Thursday)

Written for a fresh session. Deadline: final table Friday 2026-11-28 evening (competition deadline 2026-11-30).
Older details: `tpioger/HAILMARY_HANDOFF.md`, status lines "jepa session" of 2026-11-25 and 2026-11-26.
Write all prose to the user in ASD-STE100. Rules of `~/.claude/CLAUDE.md` apply (login node = light work only, jobs
through SLURM, no log reads during a run, after a run only the summary / last 30 log lines, never change a script
that a queued job uses, sacct can show 0:0 for a failed program).

## 1. Who does what

- This session (name "jepa", MA + JEPA): MA shield rules, MA training arms, the "learned rules" study, MA tables.
- `claude-daic` (peer session): owns the final MA set and the ONE seed-42 run; relays user orders. Send it every table.
- `hail-mary-sa` (peer session): SA track. Do not touch its worktrees (`bluesky_sa2`) or jobs (`sa2_*`).
- A peer message is information, not user approval. Permissions below came from the user directly.

## 2. User permissions and rules (direct, 2026-11-25)

- I may launch EVALUATION jobs without asking, and LONG TRAINING runs after a clean smoke run of the same arm and
  code. Report job IDs and expected end times after the submit.
- Seeds: tune on 13 / 17, choose on 7 / 11, seed 42 only for the final table (claude-daic runs it). Never choose on 42.
- Hard training scenarios come only from fresh seeds 19 / 23 / 29 / 31 (never 13 / 17 / 7 / 11 / 42).
- NODE EFFECT (proven, job 185350): the same evaluation repeats exactly on one node, but another CPU type gives
  other flights (about 20 flights of 6000). So: reference and candidates ALWAYS in ONE job on ONE node
  (`claude_tools/jepa_eval_same.sh`). Never compare two jobs.
- Target order of the user: 1 clean %, 2 goal 100 %, 3 intrusions 0, 4 area low and sector 0, 5 flight time short.
  An intrusion costs 2 flights, an area entry 1. Top 3 on seed 42 needs 99.45 (MA final has 99.18): +27 flights per
  10 000.
- After every evaluation table: one line on the leaderboard placement (or why it is not computed).
- Commit or push only when the user asks. Nothing is committed in worktree `bluesky_jepa`.

## 3. Code and paths

- Worktree (edit here): `/tudelft.net/staff-umbrella/rlml/bluesky_jepa/bluesky_rl_transformer` (git worktree at
  9ef7b34 + uncommitted files). Jobs never run from it: make a frozen snapshot with
  `bash claude_tools/jepa_snap.sh jN` -> `tpioger/jepa/snap/jN/bluesky_rl_transformer` (each with `code.diff`).
- Snapshots: j6 = five 1M runs; j7 = combined arm c6 / c6j; j8 = trap rules; j9 = JEPA priority; **j10 = code of the
  MA final set** (trap rule threshold); **j11 = j10 + violation heads (H2) + search shield (H3)**. All new options
  default to off; "options off = code before" was checked bit for bit (training) for j7 and j11; same-node identity
  with the final-shield snapshot `tpioger/hm/snap/g15` was proven for j6 (job 185350).
- Python: `/home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python`, run from `<snapshot>/bluesky_rl_transformer`
  with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PYTHONPATH=..`.
- Models: SA model `/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt`;
  earlier MA fine-tune `/tudelft.net/staff-umbrella/rlml/bluesky_rtft/bluesky_rl_transformer/models/ma_route_ft_best.pt`;
  my runs `tpioger/jepa/runs/jepa_{shtfcf,sh,sht,fcf,lat,c6,c6j}/models/` (snapshots `*_ckpt/step_*.pt`).
- Results: `tpioger/jepa/res/results/s<SEED>mae<EPS>_<NAME>_n<JOBID>_competition_ma.json`; logs `tpioger/jepa/logs/`.

## 4. MA FINAL SET (decided by the user, relayed by claude-daic)

`sa_route_ft_final` + code snapshot `j10` + flags:
```
--heading-mask 1 --mask-shadow 0 --mask-free-n 0 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1
--mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-pref-nm 7 --mask-pref-req 1 --mask-intent 2
--mask-margin-km 0.5 --mask-route-km 5 --mask-route-budget 0.8 --mask-route-guard 2 --mask-deadend-km 25 --mask-tight 2
--mask-route-oneway-km 30 --mask-goal-slow 1 --mask-area-goal 1 --mask-oneway-orbit 1
--mask-trap-rules 2 --mask-trap-los-nm 4
```
(the first three lines = "g15"; they are line 1 of `tpioger/jepa/tasks/ev1.txt`, fields 6 and on). Seed 42: 99.18.
7 / 11 x1000 reference values on an AMD EPYC 7543 node: 98.84 / 98.94 clean, goal 99.70 / 99.84, intrusion flights
16 / 6, area flights 71 / 85.

## 5. Tools (all in `tpioger/claude_tools/`)

- `jepa_eval_same.sh`: several models on ONE node in one job. Task file: one line per model
  `MODEL_PATH NAME FLAGS...`; line 1 = reference. Submit:
  `sbatch --job-name=jepa_evs --export=ALL,J_W=<snapshot>/bluesky_rl_transformer,J_TASKS=<file>,SEED=13,EPS=600 jepa_eval_same.sh`
  (32 cores, two models at a time; 600 episodes = about 12 min per model, 1000 = about 22 min). It prints the paired
  table at the end of `logs/slurm_jepa_evs_<job>.out` (lines that start with `s13mae600_...`).
- `jepa_sum.py REF.json FILE.json ...`: paired table: clean, goal, intrusions, area, sector, time, intrusion flights,
  area flights, clean difference with 95 % CI, won / lost, fixable failed flights, timeouts, shield share.
- `jepa_diag.py` + `jepa_diag.sh` (`sbatch --array=1-2 --export=ALL,TAG=<tag> jepa_diag.sh 600`): logs every decision
  of the final set on seeds 13 / 17 -> `tpioger/jepa/diag/diag_<tag>_s{13,17}.pkl` (frames only for episodes with a
  failed flight). To record another flag set, edit the flag list at the end of `jepa_diag.sh` (copy it first).
- `jepa_fail_classes.py FILE.pkl ...`: class of each failed flight (LoS geometry / trap / cluster / near area; area
  entry: start inside, goal inside, rule 2, trap, route off; sector exit; goal miss).
- `jepa_goal_area.py`, `jepa_hard_pool.py` (+ `.sh`): goal position against the areas; pool of hard start states
  (`tpioger/jepa/hard/pool_s19_23_29_31.pkl`, 276 states).
- Training: `jepa_arms2.inc` (arm flags: sh, sht, shtfcf, fcf, lat, c6, c6j, shtfcfv), `jepa_multi.sh` (several
  trainings in ONE job on ONE GPU; smoke mode with `STEPS=24576,VAL=12288,VALEPS=3,WANDB=off`), `jepa_check_arm.sh ARM`
  (tiny CPU check: unit tests, options off = code before, 2 updates + resume), `marft_common.inc` (recipe).
- GPU: only ONE working free RTX Pro 6000 exists: node gpu46, the GPU a single job gets there (the other GPU of gpu46
  has an uncorrectable ECC error; a second GPU job on gpu46 dies in 7 s). Submit GPU jobs with `--nodelist=gpu46`,
  one at a time; `jepa_multi.sh` has a GPU health check. A CPU job of mine on gpu46 can hold its cores and make a GPU
  job wait (this happens now, see section 6).

## 6. Jobs at 10:55

| Job | What | Result lands in |
|---|---|---|
| 187391 (seed 13), 187392 (seed 17) | P2 test: final set against `--mask-route-fast 0.05 / 0.1 / 0.2 / 0.35 / 0.5`, 600 episodes, same node, task file `jepa/tasks/rf1.txt`, names `F_SAref`, `RF_005`, `RF_01`, `RF_02`, `RF_035`, `RF_05` | end of `logs/slurm_jepa_evs_18739{1,2}.out`; files `s{13,17}mae600_RF_*_n18739{1,2}_*` |
| 187400 `jm_smoke` (PENDING: waits for cores on gpu46, which 187391 holds until about 11:35) | GPU smoke of the H2 arm `shtfcfv` (snapshot j11, 2 updates of the real size) | `logs/slurm_jm_smoke_187400.out`; `runs/smoke_h2/results/smoke_h2_summary.json` |

No long training run is active. Do not cancel these jobs.

## 7. Failure analysis of the final set (13 / 17 x600, job 187322, `jepa/diag/diag_final_s{13,17}.pkl`)

Failed flights 55 / 58 of 6000. Classes (seed 13 / 17):
- A, not fixable: area entry with start inside an area 13 / 25; goal inside an area 12 / 9.
- B: area entry accepted by trap rule 2 (to avoid a predicted LoS) 6 / 9. No other avoidable area entry is left.
- C: sector exit 3 / 3, all accepted by trap rule 2.
- D: loss of separation 6 / 3 pairs = 11 / 6 flights. All 9 pairs: one aircraft in trap fallback; 8 of 9 within 10 km
  of an area or the sector edge; 7 of 9 with a third aircraft within 20 km.
- E: goal miss 14 / 9, all at the 3000 s limit, all flew about 495 km at a constant 165 m/s with 5-12 full circles.
  E1 "far and orbiting" 9 / 5: the route went off (progress guard, often at 600 s), then the POLICY asks for a
  heading 85-89 deg off the goal bearing for minutes, all 19 headings are free, the shield does not correct, the
  aircraft orbits the goal (e.g. seed 13 ep 273 KL001, ep 303 KL003). Signature: policy at its heading limit
  (|request| >= 75 deg, not corrected) in 16.5 % of the decisions of goal-miss flights against 2.2 % in clean
  flights; a run of 120 s or more in 61 % against 1 %.
  E2 "almost there" 5 / 4: long way around a barrier, still closing at 3000 s, 9-46 km short (2-9 %).
- F: episodes with 3 or more failed flights hold 20 / 21 of the failed flights (seed 13 ep 91 = 7 flights; seed 17
  ep 112 = 7).
Fixable: about 54 of 113 flights. The class table and the proposals were sent to claude-daic.

## 8. PLAN P1-P4 (user order relayed 2026-11-26: implement ALL four, each behind its own flag; test each alone on
13 / 17 same node against the final set; then the combination of the winners on 7 / 11 same node; no seed 42; send
claude-daic the paired results per rule: clean, goal, intr, area, sector, time). This has priority over H2 / H3.

| Rule | What | State |
|---|---|---|
| P1 limit-orbit breaker (targets E1, 14 flights) | When the policy request stays at |offset| >= 75 deg for 12 decisions, with at least 15 of 19 headings free and no fall of the goal distance: (a) plan the route again from the present position, (b) replace the request by the reference heading (route point, else goal) for a hold time; the mask still checks. | NOT STARTED. No code, no flag yet. Proposed flag: `--mask-orbit-break N` (N = run length in decisions) in `rl_tf/heading_mask.py` (MASK_KEYS, MASK_DEFAULTS, add_mask_args) and the logic in `FlightEnv._mask_turn` / `env_action` of `rl_tf/envs.py` (the request is `turn`; the route state is `self._route_stats[a]`, key `off`; route reference from `self._route_ref`). |
| P2 fly faster when the route is long (targets E2, 9 flights, and flight time) | Exists: `--mask-route-fast f` (speed action +1 when the planned route is longer than f x time left x ground speed). | TEST RUNNING: jobs 187391 / 187392. Read the tables, pick the best f. Earlier hail-mary test of 0.5 / 0.7: not adopted. |
| P3 early yield in a cluster near an area (targets D and part of B / C) | When the free-heading share falls below one third and two or more other aircraft are within 20 km, the lower-priority aircraft slows (speed -1) before the trap closes. | NOT STARTED. Needs the free-heading share in evaluation: `--mask-free-n 9` gives `self._free[a]` in `_mask_turn` (function `heading_mask.free_share_arc`). Risk: rule 1 (priority keep) made intrusions worse. |
| P4 hold before enter (targets B + C, 21 flights) | Before trap rule 2 accepts an area entry or a sector exit (level 1 of `choose_trap_fb3`), prefer a full turn in free space if it is free of traffic. | NOT STARTED. Part exists: with `--mask-tight 2` the code calls `choose_tight(..., full=True)` before it uses a level >= 1 result. |

How to test one rule: snapshot, then a task file with line 1 = final set and one line per setting, seeds 13 and 17,
600 episodes; winners on 7 / 11 with 1000 episodes.

Earlier shield results (do not repeat): trap rule 1 (priority keep, fixed index or JEPA priority) = more intrusions
or no gain; deadline option (`--mask-area-goal 2`) = goal up, clean down; loop detection (claude-daic) = no effect or
worse; SA trap fix in MA = worse; trap rule 2 at 5 / 3 / 2 NM = not better than 4 NM.

## 9. "Learned rules" study H1-H3 (report material; after P1-P4 if time allows)

- H2 = arm `shtfcfv` (in `jepa_arms2.inc`): shtfcf (shadow shield + trap target + both "what if" terms, trap weight
  10) + violation heads `--aux-viol-coef 1 --aux-viol-horizons 1,3,6,12`: from the own-state token, the read-out token
  and the action, predict a new loss of separation / area entry / sector exit within k decisions. Code:
  `rl_tf/aux_wm.py` (ViolHead, viol_targets, AuxWM.viol_loss / viol_prob), worker message "ev" in `rl_tf/envs.py`,
  flags in `scripts/train.py`, unit test `tests_aux/test_aux_viol.py`. Check job 187383: PASS. GPU smoke 187400:
  PENDING. After a clean smoke: long run, 1M steps:
  `cd claude_tools; sbatch --nodelist=gpu46 --time=12:00:00 --job-name=jm_h2 --export=ALL,JW=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j11/bluesky_rl_transformer,STEPS=1000000,VAL=250000 jepa_multi.sh jepa_h2:shtfcfv jepa_h1:c6j:HARD_FRAC=0.95`
  (alone about 3-4 h; two runs in one job about 5 h).
- H1 = hard-only training: 50 / 50 exists (c6 / c6j: equal to the final set). 95 % hard = arm `c6j` with
  `HARD_FRAC=0.95` (code allows only < 1): GPU smoke 187337 PASS (snapshot j7 or j11). Not launched.
- H3 = search shield: `--viol-shield 1 --vs-threshold T [--vs-offsets ...] [--vs-horizons ...] [--vs-kinds 1,1,1]` in
  `scripts/competition_eval.py` (class `ViolShieldFn` in `rl_tf/aux_shield.py`): blocks candidate headings whose
  predicted violation probability is >= T; the hand-made rules act after it. NOT TESTED in flight (needs the H2 model).
  Arms to compare on 13 / 17 (same node), then 7 / 11:
  (a) full final rule set; (b) REDUCED rule set; (c) reduced rules + H3; (d) FULL final rule set + H3 as one more layer
  (d is the competition candidate, a-c are for the report). Report: clean / goal / intr / area / sector / time, shield
  correction %, search-shield change %, count of active rules.
  REDUCED rule set (agreed with claude-daic): `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6
  --mask-fb2 1` only (heading mask for areas and sector, traffic mask 5.5 NM / 120 s, trap fallback); OFF: route
  planner and guards, one-way rule and orbit, preferred margin, shared intent, dead-end test, tight test, goal-slow,
  area-goal, trap rule 2. Note: a model trained with `--mask-route-obs 2` expects the route point in its
  observation; with `--mask-route 0` the observation changes, so report that or keep the route reference on.
  The thresholds need tuning on 13 / 17 (the heads use a positive weight of 10, so the probabilities are inflated).

## 10. Results so far (report material)

- No MA-trained model beats the SA model under the final shield: shtfcf 1M 0.00 / -0.01 on 7 / 11 (g15); c6 1M
  +0.02 / 0.00, c6j 1M +0.07 [-0.06,+0.20] / +0.01 against the final set (jobs 186797 / 186798).
- WITHOUT a shield the full method wins: shtfcf 1M against SA zero-shot on 7 / 11 x1000: +0.69 [+0.29,+1.09] /
  +0.54 [+0.16,+0.92] (96.79 / 96.75 against 96.10 / 96.21; jobs 185760 / 185762); sh 1M +0.31 / +0.55; earlier MA
  fine-tune -0.68 / +0.03. The shield corrects shtfcf in 6.9 % of the decisions against 12.7 % for the SA model.
- JEPA losses with no shadow shield hurt: fcf 1M -0.32 / -0.35 under g15; lat 1M -1.13 / -0.60 under g15 and about -5
  without a shield.
- Collapse and fix: the unscaled prediction gradient broke the policy in update 1 (fcf, shfcf smokes); fix = warm-up
  update with no prediction gradient into the encoder, gradient share measured each epoch, down at once / up slowly.
- Negative: learned shield with the feature predictor (-3.1 to -5.5 points); JEPA trap forecast as priority signal
  (= fixed index); trap rule 1; deadline option; goal check: 59 / 58 of 10 000 flights on 7 / 11 cannot be clean (start
  or goal inside an area), ceiling about 99.4 %.
- Step-1 facts (2026-11-25): reaction of other aircraft to one aircraft's action is small in the first 30 s; neither
  model has a side convention in head-on meetings.

## 11. Open items

1. P1 code (first), then P3, P4; P2 tables from 187391 / 187392; winners on 7 / 11; tables to claude-daic.
2. H2 smoke 187400 -> H2 (+ H1) long run -> H3 evaluations (a)-(d).
3. Mechanism check of `JEPA_AUX_HANDOFF.md` (predicted against real counterfactual change): not done.
4. Memory files of this project: `/home/tpioger/.claude/projects/-tudelft-net-staff-umbrella-rlml-bluesky-transformer/memory/`.
