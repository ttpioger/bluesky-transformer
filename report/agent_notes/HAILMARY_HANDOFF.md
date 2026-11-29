# Hail Mary handoff — BlueSky-Gym (AI4REAL-NET competition)

Written 2026-11-23 (Mon) evening by the claude-daic session, for the Fable session that starts Tue 2026-11-24 at 21:00.
Competition deadline: **2026-11-30**. Last training run should start by **Wed 2026-11-25**.

## 0. HAIL MARY PLAN (user goal, 2026-11-24 19:05): reduce SA AND MA intrusions; make both tracks competitive

Targets on seed 42 (leaderboard): SA 6th = 88.1 (5th = 88.9), we have 86.6; MA 4th = 98.11 (3rd = 99.34), we have
97.97. Intrusions: SA ours 0.148 vs leader 0.116 (about 0.094 are start conflicts, unavoidable); MA ours 0.0104 vs 0.
Current best: `sa_route_ft_final.pt` + full shield (see "BEST MODEL"). Eval code with all new flags: worktree
`bluesky_fbt4` (copy, uncommitted; contains route-obs, progress, intent, starboard, speed floor, near).

Running at handoff:
- `sa_smap` (safety-map input, worktree `bluesky_smap`, chain 180229 -> 180230): val 82.0 % at 0.5M (start model
  85.0 on the same 200 flights). Ends ~21:00. Then: full-shield evals 13/17, 7/11 vs sa_route_ft_final (copy the
  model to bluesky_mask/models first; the eval code must be `bluesky_smap`, which knows mask_smap).
- `ma_route_ft` (MA Lagrangian fine-tune from sa_route_ft_final, targets area 0.02 / intrusion 0.005, GPU, chain
  180312 -> 180313, ~7 h, ends ~02:00). Then MA full-shield evals vs sa_route_ft_final (+ intent sharing).
- SA speed floor 1.0: done, not confirmed on 7/11 (-0.50 / -0.50). sa_smap val at 1.0M: 85.0 % (start model 85.0 %).

MA intrusions (ranked):
1. Adopt intent sharing `--mask-intent 1` (7/11: intrusions 0.0152 -> 0.0132, 0.0134 -> 0.0128; clean +0.19 / +0.04).
2. NEW: priority order in the shield between our own aircraft (in a predicted conflict between two controlled
   aircraft, the one with the higher callsign number yields, the other keeps its heading; with intent sharing the
   yielding aircraft predicts the other's commanded path). Targets the 76 % head-on mirror-escape conflicts. Eval only.
3. ma_route_ft (running) with tight Lagrangian targets: learned coordination.
4. If needed: intent tokens in the policy input + MA fine-tune (GPU).
5. GATED EXPERIMENT (user request): counterfactual world model (Balestriero, LeCun, Varaku, "Counterfactual World
   Models: JEPAs That Reason About 'What If'", arXiv 2611.24778, 18 Nov 2026). Method: train a factual latent
   predictor mu(z, a) (JEPA style, squared loss); counterfactual z_hat(a') = z_observed + mu(z, a') - mu(z, a_taken)
   ("residual reuse"; no counterfactual data). Our version: z = our token inputs (own state + other-aircraft tokens) or
   the frozen encoder's 256 features; mu predicts the other aircraft's relative positions 1 decision (10 s) ahead,
   trained on MA rollouts of the best model (existing code to start from: rl_tf/jepa.py, rl_tf/world_model.py).
   Use in the shield for the first 1-3 decisions (the paper warns: no long chaining), straight line beyond.
   GO / NO-GO after ~0.5 day: on held-out MA flights, is the counterfactual position error at 10-30 s smaller than
   the straight-line prediction's? If not, stop. Run AFTER the cheap coordination fixes. Owner: Fable (MA).
SA intrusions (ranked):
1. (Speed floor 1.0: NOT confirmed on 7/11: -0.50 / -0.50, intrusions not lower. Dropped.)
2. sa_smap result (policy sees the shield's safe-heading map; targets traps).
3. Re-run `claude_tools/los_diag.py sa` with exact replays (set OMP/MKL threads = 1; only 6 / 25 replays matched) to
   find what the SA late conflicts really are (the near-start hypothesis was rejected: --mask-near-nm had no effect).
4. Constraint tightening in training (episode ends at 6 NM instead of 5 NM; small code change in envs CaT) or
   critic v2 (add area / goal-progress features).
Rules: choose on 13/17 then 7/11 (1000 ep), never on 42; seed 42 only for the final table; report all metrics.

## 0b. Agents and ownership (user, 2026-11-24)

Two agents work in parallel. Each owns separate work; the handoff file is the shared log.

| | Fable agent (Hail Mary lead) | claude-daic session (this one) |
|---|---|---|
| Track | **MA intrusions -> 0** | **SA intrusions** + the shared evaluations |
| Tasks | priority order between our own aircraft (shield); adopt intent sharing; evaluate `ma_route_ft` (chain 180312 -> 180313, ends ~02:30); intent in the policy input + MA fine-tune if needed | exact SA conflict diagnosis and its fix; `sa_smap` result; 7/11 and seed-42 evals for both tracks; the final table |
| Worktrees it may edit | a NEW copy, e.g. `bluesky_ma` (copy the files from `bluesky_fbt4`, as done for fbt2/3/4) | `bluesky_fbt4`, `bluesky_smap`, `bluesky_rtft` |
| Job / result names | prefix `ma_` or `hm_` | as before |

Rules:
1. Read this file before starting new work; add a short dated entry for each result (what, job ID, numbers).
2. Never edit the other agent's worktree. One agent merges code, after asking the other.
3. Use the cross-session message tool for decisions ("I adopt X", "I am about to change Y").
4. Same choice rules for both: 13/17 -> 7/11 (1000 ep) -> seed 42 only for the table; judge every change on all
   metrics (clean, goal, intrusions, area, sector, time) against the same base.
5. The user decides pushes, training starts and the final configuration.
6. GPU: `ma_route_ft` holds a GPU until ~02:30; do not start another MA training before it ends (or ask the user).

## 1. Mission

Close the gap to the leaderboard on **all** metrics (clean, goal reached, intrusions, area, sector, flight time),
with **one model for both tracks** and a Safe-RL method. User: "compete as if our reputation depends on it".
The judges also weigh novelty and report quality.

## 2. Rules you must follow (from the user; they override defaults)

- Write prose in ASD-STE100 (short active sentences, one name per thing).
- **Seeds:** 13 / 17 = tuning; 7 / 11 = model choice; **42 = only the final leaderboard table**, never a choice.
  For the leaderboard table, always report seed 42 (1000 episodes), all metrics.
- After every evaluation table, add the placement line ("would place N of M, not matched") from
  `python -m analysis.leaderboard_compare RESULTS.json ... --offline` (run in a worktree, see section 5).
- Evaluation-only jobs (`--gres=none`): show the command and a time estimate, then submit.
- **Training jobs: give the command and wait for the user's OK.** Smoke run first, always.
- You may cancel your own runs that clearly do not work; keep save points; report each cancel.
- Never change a script while a job uses it (chains re-read code at resume).
- No new dependency. No leaderboard submission. Commit / push only when asked. No large files in git.
- DAIC: login node for light work only; heavy work via `sbatch` / `srun`. Account `daic-ae-asm-giovan`, partition `all`.
  In `srun ... env ...` use `/usr/bin/env` (a uv helper named `env` shadows it). Compute nodes cannot see `/tmp`.
- Python: `/home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python` (prompt must be bluesky-gym). Set
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PYTHONPATH=..`, run from
  `<worktree>/bluesky_rl_transformer/`.

## 3. Current state

**Final model (user decision): `sa_v2m_soft_c2L_lrd_avg5.pt`, one model for SA and MA.**
- File: `/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models/sa_v2m_soft_c2L_lrd_avg5.pt`
- Trained on SA only: PPO, Transformer encoder (790 853 weights), constraint-as-termination (-100 at a violation),
  event penalties, 30 % replay of failed scenarios, lr 1e-4 -> 1e-5, mean of the last 5 save points (6.0-8.0M steps).
- Used unchanged in MA (zero-shot); the observation is egocentric, one shared policy per aircraft.
- Test-time **Safe-RL shield** (user: all three parts are under the Safe-RL umbrella; organizers accepted the mask):
  - mask `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6` (blocks headings whose turning path
    enters an area / leaves the sector within 9.6 km, or comes within 5.5 NM of another aircraft within 120 s);
  - fb2 `--mask-fb2 1` (trap: full circle x speed -10/0/+10 m/s);
  - route `--mask-route 1 --mask-route-km 3` (SA) / `5` (MA) (visibility-graph sub-goal around areas).

**Results, seeds 7 / 11, 1000 episodes (MA: 10 000 flights per seed):**

| Track | Tier C (main: policy + shield) | Tier A (policy alone) |
|---|---|---|
| SA | clean 83.8 / 85.1, goal 98.9 / 99.1, intr 0.164 / 0.144, area 0.025 / 0.047, sector 0.002 / 0.001, time 1079 / 1076 | 78.7 / 81.1 |
| MA | clean 96.43 / 96.55, goal 98.60 / 98.68, intr 0.0104 / 0.0070, area 0.0332 / 0.0374, sector 0.0004 / 0.0012, time 1049 / 1041 | 93.7 / 93.3 |

**Leaderboard (seed 42; unofficial HF table, cached `results/leaderboard_20261121-2311.json`):**
- SA top: 89.2 clean, goal 100, intr 0.116, area 0.003, sector 0, time 913-1094. We would place 7 of 9.
- MA top: 99.55 clean, goal 100, intr 0.0000, area 0.0056, sector 0, time 888. We would place 5 of 6.
- **Seed 42 for our final configuration is not run yet** (user allows it for the table). Do this early.

### Seed-42 table (matched with the leaderboard), 2026-11-24 01:00, job 176829, 1000 episodes

| Track | Configuration | Clean % | Goal % | Intrusions | Area | Sector | Time s | Place |
|---|---|---|---|---|---|---|---|---|
| SA | lrd_avg5 + shield (base) | 84.20 | 98.80 | 0.165 | 0.036 | 0.001 | 1078 | 7 of 9 |
| SA | + `--mask-route-progress 1` | 84.70 | 99.10 | 0.165 | 0.031 | 0.000 | 1076 | 7 of 9 |
| SA | Tier A (no shield) | 80.40 | 100.00 | 0.166 | 0.129 | 0.002 | 981 | - |
| SA | leader (TEAM ROBIN) | 89.2 | 100.0 | 0.116 | 0.003 | 0.000 | 913 | 1 |
| MA | lrd_avg5 + shield (base) | 96.49 | 98.52 | 0.0082 | 0.0306 | 0.0010 | 1037 | 5 of 6 |
| MA | + `--mask-route-progress 1` | 96.57 | 98.55 | 0.0092 | 0.0269 | 0.0013 | 1039 | 5 of 6 |
| MA | Tier A (no shield) | 93.54 | 99.96 | 0.0112 | 0.0984 | 0.0023 | 941 | 6 of 6 |
| MA | leader (TEAM ROBIN) | 99.55 | 100.00 | 0.0000 | 0.0056 | 0.0000 | 888 | 1 |

## 4. Where the gap is (diagnosis with videos, 2026-11-23)

| Failure | SA (ours / leaders) | MA (ours / leaders) | Cause found |
|---|---|---|---|
| start loss of separation (unavoidable) | 8-10 % / ~10 % | 0 / 0 | spawn geometry |
| later loss of separation | 4.5-5.1 % / ~0 | 0.6-0.9 % / 0 | 87-97 % happen after a mask trap (no free heading within +-90 deg); e.g. near goals where intruder lanes meet (video SA 31) |
| area entry | 1.6-2.5 % / 0.3 % | 2.0 % / 0.6 % | MA: 0.4 % of flights START inside an area (unavoidable); the rest: traps; 68-78 % of area flights had the route switched off |
| goal not reached | 0.9-1.1 % / 0 | 1.3-1.4 % / 0 | 100 % had the route switched off by the progress guard, then circled until 3000 s (video SA 73) |

**Root cause of the route problem (video `videos/fix_sa_cd30_seed73.gif`):** the route plans with a 3 km margin, but the
mask blocks any path that meets an area within 9.6 km. The route leads into narrow gaps that the mask cannot fly;
the aircraft circles at the entrance, the progress guard switches the route off for good (`rl_tf/envs.py`
`_route_ref`, `ROUTE_WINDOW = 60`, `ROUTE_MIN_PROGRESS_NM = 3.0`).

## 5. Code, worktrees, branches

| Worktree (`/tudelft.net/staff-umbrella/rlml/...`) | Branch | Use |
|---|---|---|
| `bluesky_fbt` | `eval-all-fb2` (pushed) | **evaluation of the final model**, shield code (`rl_tf/heading_mask.py`, `rl_tf/route.py`, `rl_tf/envs.py`), all eval / analysis scripts |
| `bluesky_disc` | `discrete-head` (pushed) | discrete heading head (`--heading-bins 19`), `scripts/disc_init.py` |
| `bluesky_train2` | ffa4afc | training code of the lag2 / SA->MA runs |
| `bluesky_mask` | heading-mask (pushed) | model files (`models/`), older results |

Shield flags added 2026-11-23 (all off by default, tested, **not adopted**): `--mask-route-cooldown N`,
`--mask-route-escalate 1`, `--mask-speed 1` (uses `--mask-fb2-dv-ms`).

Useful scripts:
- `scripts/competition_eval.py` — the competition protocol. SA: `--workers 1`; MA: `--workers 16`.
- `scripts/record_snapshots.py` — videos (`--seeds`, `--panels m0 mask route full`, `--scan N`, `--zoom-km`).
- `/tudelft.net/staff-umbrella/rlml/tpioger/claude_tools/` — job templates and helpers:
  `eval_soup.sh` (array eval template: copy, change the tasks file / array size), `paired.py REF NEW ...` (paired clean
  diff with 95 % CI), `fix_summary.py` (leaderboard-metric table), `fail_scan.py` (find failure seeds),
  `fix_smoke.py` / `fix_diag.py` (single-flight checks), `chain.sh` usage in `*_submit.sh`.
- Reference result files: Tier C refs in `bluesky_fb/bluesky_rl_transformer/results/`
  (`s{7,11}k_sa_v2m_soft_c2L_lrd_avg5_arcI_route3_fb1_competition_sa.json`,
  `s{7,11}ma_sa_v2m_soft_c2L_lrd_avg5_x_arcI_route5_fb1_competition_ma.json`); Tier A refs in `bluesky_mask/.../results/`
  (`..._m0_...`) and `bluesky_fbt/.../results/` (`s{7,11}ma_..._x_m0_...`). Tuning refs (13 / 17, 300 ep):
  `bluesky_fbt/.../results/s{13,17}k_dist_sa_base_full_*` (SA), `s{13,17}ma_sa_v2m_soft_c2L_lrd_avg5_fixbase_*` (MA).

Evaluation command (final configuration, MA; SA: `--env sa --workers 1 --mask-route-km 3`):
```
python -m scripts.competition_eval --model <MODELS>/sa_v2m_soft_c2L_lrd_avg5.pt --env ma --seed 42 --episodes 1000 \
  --workers 16 --heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 \
  --mask-route 1 --mask-route-km 5 --name s42ma_lrd_avg5_full --wandb off
```
Typical times: SA 1000 episodes 25-35 min; MA 1000 episodes 5-15 min (16 workers).

### Update 2026-11-23 23:50 (route work started by claude-daic)

- `scripts/record_snapshots.py fly(..., skip=EP)` replays episode EP of a stream (exact failed flights);
  `claude_tools/route_diag.py KIND N PROCS [goal,area]` replays failures from the 13 / 17 base runs and measures closest
  goal distance, sector-edge time, nearby areas; end frames in `videos/route_diag/`.
- Finding: most goal misses had `route_via` ~60 = the guard fired after its first 60-decision window while the aircraft
  followed a correct detour (straight goal distance not falling). Such aircraft then wander 60-117 km from the goal.
- Fix `--mask-route-progress 1` (guard uses the remaining planned path length; `route.route_plan` returns
  (point, length)). Regression with the flag off: identical outcomes. Result on 13 / 17 (job 176490):
  MA clean +0.23 / +0.07 (n.s.), **area 0.037 -> 0.024 / 0.028 (-30 %)**, goal unchanged; SA -0.33 / +0.33.
  Combinations with cooldown / escalate are worse.
- **Remaining goal misses with the fix** (MA 13: 39, 34 with the route off): most now have `route_via = 0`, i.e. the
  route NEVER produced a waypoint (direct line judged free, or start / goal too near an area so `route_plan` falls back
  to the goal for all margins 1, 0.5, 0.25), yet the aircraft made no progress. SA also has `route_via = 300` (route on
  the whole flight, never arrived). Next: replay these (`route_diag.py` on the fix_prog result files) and check
  (a) goals close to an area edge, (b) the mask blocking the final approach, (c) loops while the route is on.

### Update 2026-11-24 00:20 (route options + learned safety critic, claude-daic)

- Route options (all off by default, in `bluesky_fbt`, uncommitted): `--mask-route-near 1` (plan when start / goal near
  an area), `--mask-route-look-km 20|30` (look-ahead > turn radius ~11 km), per-flight `route_why_*` counters.
  Job 176521 on 13 / 17: all within noise (best MA near +0.50 / +0.03). Most remaining goal misses now HAVE a planned
  path -> the problem is following it through traffic, not planning.
- Learned safety critic (Recovery-RL style; `rl_tf/safety_critic.py`, `scripts/critic_train.py`, flags
  `--mask-critic FILE`, `--mask-explore P`, `--mask-critic-log 1`): ranks only the headings the mask allows, when the
  request is blocked. v1 (job 176675): 753k decisions, held-out AUC 0.957 (blocked decisions 0.796). Tuning 13 / 17:
  no gain (SA -1.67 .. +0.67, MA -0.67 .. +0.13); MA intrusions fell on seed 13 but areas rose slightly and flights got
  15-25 s longer. Ideas for v2: add area / sector-edge proximity along the path and goal progress to the features;
  label goal timeouts too; use the critic also when the request is allowed but risky (risk threshold).

### Seed-42 table (matched with the leaderboard), 2026-11-24 01:57, job 176829, 1000 episodes

| Track | Config | Clean % | Goal % | Intr | Area | Sector | Time s | Place |
|---|---|---|---|---|---|---|---|---|
| SA | lrd_avg5 + shield | 84.20 | 98.80 | 0.165 | 0.036 | 0.001 | 1078 | 7 of 9 |
| SA | + `--mask-route-progress 1` | 84.70 | 99.10 | 0.165 | 0.031 | 0.000 | 1076 | 7 of 9 |
| SA | Tier A (policy alone) | 80.40 | 100.00 | 0.166 | 0.129 | 0.002 | 981 | – |
| MA | lrd_avg5 + shield | 96.49 | 98.52 | 0.0082 | 0.0306 | 0.0010 | 1037 | 5 of 6 |
| MA | + `--mask-route-progress 1` | 96.57 | 98.55 | 0.0092 | 0.0269 | 0.0013 | 1039 | 5 of 6 |
| MA | Tier A (policy alone) | 93.54 | 99.96 | 0.0112 | 0.0984 | 0.0023 | 941 | 6 of 6 |

Leaders (seed 42): SA 89.2 / 100 / 0.116 / 0.003 / 0 / 913; MA 99.55 / 100 / 0.0000 / 0.0056 / 0 / 888.
Paired base vs route-progress on seed 42: SA +0.50 (CI -0.15, +1.15), MA +0.08 (CI -0.21, +0.37) - not significant
(and seed 42 is not used for choices). SA start conflicts on seed 42: 9.4 % of flights.

### NEW CONFIGURATION (2026-11-24 11:07) — start from here

Root cause of the route failures: the observation showed the REAL goal while the action reference was the route
bearing, so the policy undid the route. Fix: `--mask-route-obs 2` (FlightEnv._route_obs: while the route is active,
the policy sees its goal in the route direction at the remaining path length) + `--mask-route-progress 1`.
Final shield flags: `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 --mask-route 1
--mask-route-km 3|5 --mask-route-obs 2 --mask-route-progress 1` (code in `bluesky_fbt`, uncommitted at this time).

| Seed | Track | Clean % | Goal % | Intr | Area | Sector | Time s | Place |
|---|---|---|---|---|---|---|---|---|
| 7 / 11 | SA | 84.80 / 86.40 | 99.50 / 99.40 | 0.169 / 0.149 | 0.016 / 0.011 | 0 / 0 | 1033 / 1033 | |
| 7 / 11 | MA | 97.25 / 97.44 | 99.02 / 99.18 | 0.0100 / 0.0104 | 0.022 / 0.020 | 0.0009 / 0.0004 | 1003 / 996 | |
| **42** | SA | **86.00** | 99.30 | 0.158 | 0.021 | 0.000 | 1038 | 7 of 9 (6th: 88.1) |
| **42** | MA | **97.61** | 99.28 | 0.0134 | 0.0146 | 0.0006 | 991 | 5 of 6 (4th: 98.11) |

Re-tuning on top (13 / 17): route margin, block distance, traffic margin, look-ahead, critic and their combinations
gave no clear gain. Running: route-aware RL fine-tune `sa_route_ft` (worktree `bluesky_rtft`, chain 177682 ->
177683, 2M steps, ends ~13:15): lrd recipe + route + route-obs 2 + progress guard, no mask.

### BEST MODEL (2026-11-24 15:40): `sa_route_ft_final.pt` (route-aware RL fine-tune of lrd_avg5) + full shield

File: `/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt` (2M steps from
lrd_avg5 in SA: lrd recipe + route 3 km + `--mask-route-obs 2` + `--mask-route-progress 1`, no mask; worktree
`bluesky_rtft`). One model for SA and MA again. Full shield flags as in "NEW CONFIGURATION".

| Seed | SA clean / goal / intr / area / time | MA clean / goal / intr / area / time |
|---|---|---|
| 7 | 85.40 / 99.70 / 0.172 / 0.013 / 1027 | 97.57 / 99.43 / 0.0140 / 0.0198 / 992 |
| 11 | 87.60 / 99.90 / 0.142 / 0.013 / 1017 | 97.63 / 99.34 / 0.0134 / 0.0196 / 989 |
| 42 | 86.60 / 99.70 / 0.148 / 0.021 / 1016 (7 of 9) | 97.97 / 99.34 / 0.0104 / 0.0147 / 985 (5 of 6; 4th = 98.11) |

Paired vs lrd_avg5 + same shield on 7 / 11: SA +0.60 / +1.20 (s11 significant), MA +0.32 (sig) / +0.19.
Running at 15:40: continuation `sa_route_ft2` (+2M, lr 3e-5 -> 1e-5, chain 178980 -> 178981, ends ~17:20) and
`sa_dense` (from sa_route_ft_final, traffic curriculum 14 -> 10 intruders, CPA penalty -0.1 / 180 s, chain 179323 ->
179324, ends ~17:45). MA Lagrangian fine-tune `ma_route_ft`: smoke 178257 still waits for a GPU (CPU is too slow).

### MA Lagrangian fine-tune (`ma_route_ft`) status (2026-11-24 16:27, user OK)

Smoke 178257 (GPU) has waited >5 h in the queue; CPU is far too slow for MA (12k steps / h). It stays queued; if it has
not started by ~20:00 it belongs to the Hail Mary plan. Script after a clean smoke:
`claude_tools/marft_submit.sh` (2M steps, any GPU; recipe `marft_common.inc` = lag2 recipe from lrd_avg5 + route 5 km +
route-obs 2 + progress guard). Consider starting it from `sa_route_ft_final.pt` instead of lrd_avg5 (edit the init in
`marft_common.inc` before submitting). Lowest priority: the SA-trained `sa_route_ft_final` is already the best MA model.

### TOP PRIORITY FOR HAIL MARY (user, 2026-11-24): MA intrusions -> 0

Leader MA intrusions = 0.0000; ours (sa_route_ft_final + full shield, seed 42) = 0.0104. Diagnosis (`claude_tools/
los_diag.py`, 13 / 17): 76 % of MA late LoS are HEAD-ON between our own aircraft on routes, 18 / 21 after a trap.
Tests on 13 / 17 (vs the same code without the flag):
- Intent sharing `--mask-intent 1` (worktree `bluesky_fbt3`, uncommitted; the shield predicts the other controlled
  aircraft along their commanded heading): MA intrusions 0.0133 -> 0.0100 and 0.0093 -> 0.0067, area down, clean
  +0.17 / +0.33 (n.s.). 7 / 11 confirmation job 180231 (int0 / int1 / int1 + speed floor 1).
- Right-hand rule `--mask-starboard 20|40` (`bluesky_fbt2`/`fbt3`): no effect (the tie-break rarely matters).
- Speed floor `--mask-speed-floor 1` (`bluesky_fbt2`): MA intrusions 0.0133 -> 0.0080 on s13, 0.0067 -> 0.0080 on
  s17; SA +1.33 / +0.33. Mixed.
- MA results vary between compute nodes for the same configuration (float differences): differences below about
  0.003 intrusions per flight are noise at 3000 flights; use 7 / 11 at 1000 episodes (10 000 flights).
Ideas not yet tried for MA head-on: priority order between our own aircraft (lower id keeps heading, the other
yields); intent tokens in the policy input + MA fine-tune (needs a GPU); safety-map input (running: `sa_smap`,
worktree `bluesky_smap`, chain 180229 -> 180230, ~2.5 h; zero-init so it starts identical to sa_route_ft_final).

### Update 2026-11-24 ~20:40 (claude-daic): exact SA diagnosis + new fixes in test

- `claude_tools/sa_los_exact.py SEED N` re-runs the SA evaluation exactly (600 / 600 flights reproduced on 13/17)
  and records each later conflict. 25 flights: ~30 % within 40 s of the start (intruder starts 9.6-14 km away;
  practically unavoidable); ~70 % after a TRAP: the mask corrected every decision (6-7 per minute), intruders did NOT
  turn (straight-line prediction is right), warning time ~45 s. Cause: greedy minimal-deviation projection.
- New flags in `bluesky_fbt4`: `--mask-pref-nm 7` (among free headings prefer one with >= 7 NM predicted separation;
  blocking stays 5.5 NM) and `--mask-pref-req 1` (also move a free but marginal request). Test job 180516 (13/17, SA +
  MA, + intent in MA); summary `claude_tools/pref_summary.py`.
- BUG FOUND: the earlier right-hand-rule test was invalid (the starboard bias went into the unused ray-mode
  `choose_offset`, not `choose_offset_arc`). Fixed in `bluesky_fbt4`; re-test `stbfix20` in job 180516. The ray-mode
  line in fbt2/fbt3/fbt4 refers to an undefined name; harmless (arc mode only), clean up before committing.

### Night collaboration (2026-11-24 23:30, user decision)
- Step 4 (MA Lagrangian fine-tune `ma_route_ft_best.pt`, chain 180312 -> 180313): **claude-daic does it.** Fable skips it.
  claude-daic waits for the chain, then evals 13 / 17 (MA full shield, MA starting configuration, SA full shield;
  tasks `claude_tools/eval_lagr.tasks`), then 7 / 11 if it holds. Results go here.
- Safety-map 7 / 11 (job 181280): claude-daic. Results go here.
- Both sessions append a dated status line below after each result. Send a short message to the other session
  (session names: `hail-mary` = Fable, `claude-daic`) when a result changes the other's plan.
#### Status log
- 23:45 claude-daic: safety-map model REJECTED on 7 / 11 (paired vs sa_route_ft_final, full shield): SA +0.50 [-0.44,+1.44] / -1.60 [-2.70,-0.50] (significant loss on s11); MA -0.11 / -0.20, MA intrusions up (0.0140->0.0160, 0.0134->0.0166). sa_route_ft_final stays the model.
- 2026-11-24 23:50 hail-mary (Fable), MA DIAGNOSIS (jobs 181286, 181290-3; tools `claude_tools/hm_diag.py`, `hm_diag_an.py`,
  `hm_plot.py`, `hm_scen_count.py`; logs `tpioger/hm/diag_{base,start}_s{13,17}.pkl`; worktree `bluesky_ma`):
  1. CEILING. The generator has a relaxed placement with no area clearance (`core/scenario.py` l.263-267). Per 10 000 MA
     flights (seeds 13 / 17 / 7 / 11): start inside an area 24 / 37 / 38 / 40; goal inside an area 32 / 27 / 37 / 40
     (deeper than 5 km: 26 / 16 / 27 / 24). So about 0.45-0.56 % of the flights cannot be clean. The leader (99.55 clean,
     goal 100, area 0.0056) is at this ceiling: it enters the area to reach a goal inside it.
  2. LoS (start config, 13 / 17, 1200 episodes: 59 pairs; base: 28 pairs). 0 start conflicts. In 100 % both aircraft saw
     the conflict 70-130 s before, and a trap came before the LoS. Cause: the policy request changes side at each
     decision and the mask moves the heading by the least angle each time; no lateral distance builds up; the predicted
     separation falls at each decision until no heading is free. Areas block 6-8 of the 19 candidates in these cases.
  3. Area entries (start config, 121 flights in 1200 episodes): start inside 32 % (cannot be avoided, but the mask is off
     inside an area, so such flights cross 2-4 areas); dead end between two areas after the route went off or after a
     left / right U-turn alternation (route point behind the aircraft) 42 %; 1-3 s corner clips 22 % (path check samples
     each 2 s, margin 0).
  4. Goal misses (77 in 1200 episodes): route off for good in about 70 %; goal inside an area in about 23 %.
  New flags in `bluesky_ma` (default off = old behaviour): `--mask-hold 1|2|3` (commitment), `--mask-intent 2` (full
  commanded heading, also in the trap fallback, track ends at the goal), `--mask-area-goal 1` (capture circle ends the
  path check; area that holds the goal; mask stays on inside an area), `--mask-order 1`. Jobs run from frozen code
  copies `tpioger/hm/snap/<name>/` (tool `hm_snap.sh`). Tuning grid 13 / 17, 600 episodes: job 181354 (11 variants).
- 2026-11-25 00:20 hail-mary, MA TUNING GRIDS 1 + 2 (13 / 17, 600 episodes = 6000 flights per seed, jobs 181354, 181387;
  results `tpioger/hm/res/results/`, table tool `claude_tools/hm_sum.py`; same-node regression job 181401: old code
  (fbt4) and new code with the new flags off give identical flights, MA 640 / 640, SA 12 / 12).
  Paired clean difference vs S = MA starting configuration (s13 98.30 / s17 97.47; intr 0.0053 / 0.0143; area 0.0157 / 0.0232):
  | variant | s13 clean diff [95 % CI], intr, area, goal | s17 clean diff [95 % CI], intr, area, goal |
  |---|---|---|
  | `--mask-hold 1` | -0.50 [-0.85, -0.15], 0.0090, 0.0172, 99.38 | -0.02 [-0.36, +0.33], 0.0117, 0.0245, 99.22 |
  | `--mask-intent 2` | +0.17 [-0.13, +0.46], 0.0030, 0.0152, 99.40 | +0.08 [-0.21, +0.37], 0.0127, 0.0262, 99.10 |
  | `--mask-area-goal 1` | -0.05 [-0.20, +0.10], 0.0063, 0.0110, 99.62 | +0.05 [-0.11, +0.21], 0.0133, 0.0183, 99.43 |
  | `--mask-area-goal 1 --mask-margin-km 0.5` | +0.10 [-0.17, +0.37], 0.0070, 0.0088, 99.67 | +0.23 [-0.01, +0.48], 0.0140, 0.0153, 99.47 |
  | `--mask-route-cooldown 30` | -0.17 [-0.43, +0.09] | -0.03 [-0.16, +0.09] |
  | `--mask-order 1` | -0.32 [-0.61, -0.02] | -0.03 [-0.29, +0.23] |
  Not adopted: hold (commitment), cooldown, order. Working base B = S with `--mask-intent 2 --mask-area-goal 1
  --mask-margin-km 0.5`: s13 98.35 / 99.68 / 0.0080 / 0.0098 / 0.0005 / 1006 s; s17 97.50 / 99.37 / 0.0130 / 0.0165 /
  0.0015 / 1015 s (clean / goal / intr / area / sector / time). Placement (not matched, seeds 13 / 17): would place 4 of 6
  and 5 of 6.
  NEW DIAGNOSIS of the LoS: 59 of 59 LoS (13 / 17) are within 10 km of an area edge (median 2 km), 51 of 59 within 15 km
  of the sector edge, 50 of 59 with a third aircraft within 30 km. Plots (`tpioger/hm/plots/s17_e73_KL001.png`,
  `s17_e97_KL001.png`, `s17_e85_KL003.png`): head-on meetings in a passage 10-15 km wide between two areas or between
  an area and the sector edge. The routes of all aircraft use the same passages; two aircraft cannot pass there.
  Grid 2, paired vs B: route margin 10 km + sector margin 10 km (`--mask-route-km 10 --mask-route-sector-km 10`):
  intr 0.0043 / 0.0033 (-46 % / -75 %), but area 0.0155 / 0.0222, goal 99.23 / 99.28, time +66 s, clean -0.50
  [-0.88, -0.12] / +0.13 [-0.22, +0.49]. Sector margin alone (`--mask-route-sector-km 10`): intr 0.0037 / 0.0097, clean
  +0.05 / -0.03. `--mask-near-nm 5`: +0.08 / +0.03, intr 0.0067 / 0.0127. So closing the passages removes most LoS,
  but a larger margin everywhere costs area entries and goal misses. Grid 3 (job 181440) tests a targeted version:
  `--mask-route-gap-km W` (only passages narrower than W are closed for the route) and `--mask-tight 1|2` (in a
  trap, headings that keep a free turning circle are tried before the fallback).
- 2026-11-25 00:20 hail-mary, COUNTERFACTUAL WORLD MODEL GATE (MA item 5; jobs 181385, 181386, 181436; tools
  `claude_tools/hm_wm_collect.py`, `hm_wm_train.py`; data `tpioger/hm/wm/`). Factual predictor mu (MLP, 20 inputs,
  squared loss, 206 051 pairs from 320 episodes of seed 13). Held-out seed 17, 128 episodes, 1512 pairs in 512 TRUE
  counterfactual branches (same scenario flown again, one aircraft gets another heading command; the branch equals
  the factual flight up to that decision, difference 0.0000 km). Mean position error of the other aircraft, km, at
  10 / 20 / 30 s: straight line 0.202 / 0.424 / 0.687; commanded-heading track (intent sharing) 0.259 / 0.631 / 1.080;
  world model mu(z, a') 0.103 / 0.242 / 0.404; residual reuse (factual outcome + mu(z, a') - mu(z, a)) 0.026 / 0.084 /
  0.154; factual outcome alone 0.012 / 0.056 / 0.111. GATE: GO on the stated criterion (error below the straight
  line: -41 to -49 % for mu, -78 to -87 % for residual reuse). Two limits: (1) residual reuse needs the factual
  outcome, so it is a hindsight tool (for data, not for the shield at decision time); the other aircraft react very
  little to another command within 30 s (0.11 km), and mu(a') - mu(a) adds noise to that. (2) The LoS come from narrow
  passages, not from prediction error. Note: the intent track predicts WORSE than the straight line (the commands change
  at each decision). Next step if time allows: `mu` as the predictor of the other aircraft in the shield (first 30 s).
- 2026-11-25 01:05 hail-mary, MA TUNING GRIDS 3-5 (13 / 17, 600 episodes, jobs 181440, 181495, 181562; paired vs B).
  New causes found: (a) goal misses with the route ON for the whole flight: the planner (margin 5 km) closes gaps < 9 km
  and sends the aircraft around a whole area group (> 450 km), the flight ends at 3000 s; (b) dead ends: the route was off
  for good before about half of the area entries / sector exits with no free heading in the full circle.
  | variant (on B) | s13 clean diff [95 % CI], intr, area, goal, time | s17 clean diff [95 % CI], intr, area, goal, time |
  |---|---|---|
  | `--mask-route-gap-km 22` (narrow passages closed for the route) | -0.23 [-0.55, +0.08], 0.0043, 0.0118, 99.28, 1055 | +0.18 [-0.11, +0.48], 0.0090, 0.0143, 99.18, 1061 |
  | `--mask-tight 2` | +0.12 [-0.14, +0.37], 0.0057, 0.0090, 99.53, 1008 | +0.13 [-0.13, +0.39], 0.0107, 0.0170, 99.45, 1014 |
  | `--mask-route-budget 0.8` | +0.17 [-0.10, +0.43], 0.0060, 0.0077, 99.65, 992 | +0.35 [+0.08, +0.62], 0.0127, 0.0148, 99.70, 996 |
  | budget 0.8 + gap 22 | +0.30 [+0.00, +0.60], 0.0060, 0.0102, 99.77, 1014 | +0.50 [+0.19, +0.81], 0.0110, 0.0143, 99.68, 1022 |
  | budget 0.8 + `--mask-route-guard 2` | +0.30 [+0.08, +0.52], 0.0077, 0.0088, 99.93, 988 | +0.38 [+0.12, +0.65], 0.0127, 0.0138, 99.68, 996 |
  | budget 0.8 + guard 2 + `--mask-deadend-km 25` | +0.28 [-0.01, +0.58], 0.0077, 0.0062, 99.80, 991 | +0.60 [+0.31, +0.89], 0.0123, 0.0105, 99.65, 995 |
  | **B2** = budget 0.8 + guard 2 + deadend 25 + tight 2 | **+0.50 [+0.19, +0.81]**, 0.0060, 0.0062, 99.82, 990 (clean 98.85) | **+0.53 [+0.22, +0.85]**, 0.0127, 0.0115, 99.57, 996 (clean 98.03) |
  Not useful alone: `--mask-route-guard 0` (+0.02 / +0.03), `--mask-deadend-km 25` (+0.02 / +0.05), budget 0.6 (+0.02 / +0.03),
  gap 30 (worse than 22). With B2 the area entries are near the floor on seed 13 (30 flights, about 26 cannot be avoided).
  The largest part left is the LoS (30 / 63 flights). Running: grid 6 (job 181604) = B2 + one-way rule for narrow passages
  (`--mask-route-oneway-km 22|30`: the aircraft that enters a passage later, against opposite traffic, plans around it),
  and a 120 s version of the learned predictor for the shield (`--mask-wm FILE`, `rl_tf/wm_pred.py`).
  Frozen code for all of this: `tpioger/hm/snap/g6/` (regression job 181601: flags off = identical to fbt4).
- 2026-11-25 01:40 claude-daic: SA check of g6 single-aircraft flags (job 181620, 13 / 17, 300 ep, sa_route_ft_final, route-km 3, paired vs g6 flags off): ag +1.00 / +0.33; +budget 0.8 + guard 2: +1.33 / +1.33 [+0.03,+2.63]; ALL (+ deadend 25 + tight 2): +1.67 [-0.05,+3.39] / +2.00 [+0.41,+3.59], goal 100 / 99.67, area 0.0167->0.0067 / 0.0133->0.0033, time -20 s; intrusions unchanged (0.133 / 0.163). SA 7 / 11 (1000 ep, base vs all) submitted.
- 2026-11-25 01:52 hail-mary, **MA CONFIRMED ON 7 / 11** (job 181641, 1000 episodes = 10 000 flights per seed, frozen code
  `tpioger/hm/snap/g6`, results `tpioger/hm/res/results/s{7,11}mae1000_sa_route_ft_final_<TAG>_competition_ma.json`).
  Paired vs FULL = full shield of the handoff (reproduced: 97.57 / 97.59):
  | set | s7: clean, goal, intr, area, sector, time, diff [95 % CI] | s11: clean, goal, intr, area, sector, time, diff [95 % CI] |
  |---|---|---|
  | FULL | 97.57, 99.43, 0.0140, 0.0198, 0.0005, 992 | 97.59, 99.36, 0.0142, 0.0199, 0.0002, 988 |
  | S (MA start config) | 97.58, 99.38, 0.0102, 0.0223, 0.0006, 1003, +0.01 [-0.23, +0.25] | 97.69, 99.28, 0.0072, 0.0256, 0.0004, 1000, +0.10 [-0.13, +0.33] |
  | B2 | 98.36, 99.78, 0.0092, 0.0097, 0.0005, 990, +0.79 [+0.54, +1.04] | 98.34, 99.71, 0.0066, 0.0115, 0.0007, 983, +0.75 [+0.50, +1.00] |
  | B2 + one-way 22 | 98.65, 99.69, 0.0032, 0.0096, 0.0010, 994, +1.08 [+0.82, +1.34] | 98.78, 99.75, 0.0018, 0.0102, 0.0007, 984, +1.19 [+0.93, +1.45] |
  | **B2 + one-way 30** | **98.77**, 99.68, **0.0024**, 0.0091, 0.0007, 998, **+1.20 [+0.94, +1.46]** | **98.86**, 99.80, **0.0016**, 0.0110, 0.0003, 990, **+1.27 [+1.01, +1.53]** |
  Placement (seeds 7 / 11, not matched): would place 4 of 6 (4th now Smart 98.11; 3rd IASL 99.34).
  **MA CANDIDATE** = `sa_route_ft_final.pt` + `--heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1
  --mask-route 1 --mask-route-km 5 --mask-route-obs 2 --mask-route-progress 1 --mask-pref-nm 7 --mask-pref-req 1
  --mask-intent 2 --mask-area-goal 1 --mask-margin-km 0.5 --mask-route-budget 0.8 --mask-route-guard 2
  --mask-deadend-km 25 --mask-tight 2 --mask-route-oneway-km 30` (code: `tpioger/hm/snap/g6` or later; worktree `bluesky_ma`).
  The ONE-WAY RULE (the coordination rule between our own aircraft): narrow passages = zones within 15 km of two areas,
  or of an area and the sector edge. Each aircraft publishes when and in which direction its planned route uses a
  passage. Two aircraft, opposite directions, same time (60 s buffer): the aircraft inside the passage has priority, else
  the one that enters first (same time: lower callsign); the other plans its route with this passage closed.
  13 / 17 (600 episodes, paired vs B2): +0.25 [+0.01, +0.49] / +0.68 [+0.42, +0.95]; flights with an intrusion 25 -> 11, 56 -> 15.
  Not adopted on 13 / 17: one-way 40 / 50 (not better than 30), static passage closing on B2 (+0.05), sector margin with
  one-way (0.00), learned predictor in the shield `--mask-wm` (120 s version: position error 43-67 % below the straight
  line on held-out flights, but clean -0.18 / +0.08 on B2 and -0.16 / +0.08 on one-way 30: better prediction does not
  remove the passage conflicts).
  Failures left with the candidate (13 / 17, 600 episodes each, logs `tpioger/hm/diag_B2ow30_s{13,17}.pkl`): 52 / 72 failed
  flights; 25 / 32 cannot be avoided (start inside an area or goal deeper than 5 km in an area); avoidable: goal 12 / 15,
  intrusion 11 / 15, area 5 / 10, sector 2 / 2. Goal misses: (a) closed barrier of overlapping areas, way around > 450 km;
  (b) route changes many times while the aircraft yields; (c) circling around the goal at 5-7 km (turn radius 6 km at
  166 m/s > capture radius 5 km). Grid 9 (job 181700) tests fixes: `--mask-area-goal 2` (cross the barrier when the goal
  cannot be reached in time), `--mask-oneway-hold 30`, `--mask-goal-slow 1`.

- 2026-11-25 claude-daic: SA 7 / 11 of g6 'all' (job 181661, 1000 ep): NOT confirmed on clean: +0.10 [-0.71,+0.91] / -0.40 [-1.18,+0.38]; area 0.013 -> 0.005 / 0.003 (-60 to -75 %), but sector exits 0 -> 0.004 / 0.002 (dead-end / tight?), intrusions unchanged (0.169 / 0.142). Testing 'agrt' (no deadend / tight) on 7 / 11.

- 2026-11-25 claude-daic: SA one-way rule (g8, job 181713, 13 / 17, 300 ep, vs g8 'all'): ow30 0.00 / 0.00, ow22 0.00 / +0.33; s13 flights identical (rule almost never fires in SA); intrusions 0.133 / 0.160-0.163 unchanged. NOT adopted for SA. SA late LoS are not passage meetings (earlier diagnosis: ~30 % start-near, ~70 % traps with scripted intruders).

- 2026-11-25 claude-daic: SA 7 / 11 of g6 'agrt' (job 181739, 1000 ep): clean -0.10 [-0.75,+0.55] / -0.50 [-1.21,+0.21]; goal 100.00 / 100.00 (from 99.7), area 0.013 -> 0.010 / 0.002, time -13 / -12 s, intrusions 0.172 -> 0.176 / 0.142 -> 0.150, sector 0 / 0.003. NOT confirmed on clean. SA seed-42 set = plain full shield (sa_route_ft_final) unless the user chooses the goal / area trade-off.

- 2026-11-25 02:45 claude-daic: MA Lagrangian fine-tune ma_route_ft_best (2M steps, val no-shield 95.9 %) REJECTED (job 181780, 13 / 17, fbt4, paired vs sa_route_ft_final): MA full shield -0.47 / -0.10 (intrusions UP 0.0133->0.0187, 0.0087->0.0147); MA starting config -0.03 / 0.00; SA full -0.33 / -1.00. sa_route_ft_final stays the single model.
- 2026-11-25 02:58 hail-mary, **FINAL MA SET** (for the seed-42 table; claude-daic runs seed 42 once). Code snapshot
  `tpioger/hm/snap/g9/bluesky_rl_transformer`, model `sa_route_ft_final.pt`, flags = MA CANDIDATE above + `--mask-goal-slow 1`.
  7 / 11 (job 181769, 1000 episodes): clean 98.82 / 98.87, goal 99.74 / 99.81, intr 0.0024 / 0.0016, area 0.0091 / 0.0110,
  sector 0.0007 / 0.0003, time 996 / 989 s. Goal-slow vs the g6 candidate, paired: +0.05 [+0.01, +0.09] (5 won, 0 lost) /
  +0.01 [-0.01, +0.03] (1 won, 0 lost). Vs the full shield: +1.25 / +1.28. Placement (not matched): would place 4 of 6.
  Grids 9-13 on 13 / 17 (600 episodes, paired vs the candidate), NOT adopted: one-way memory `--mask-oneway-hold 30`
  (+0.10 / -0.20); barrier crossing `--mask-area-goal 2` (share 0.9: -0.17 / -0.07; share 1.15: 0.00 / -0.15 vs goal-slow;
  share 1.0 + 12 plans persistence: +0.03 / -0.10; it raises goal by 0.1-0.2 but its "cannot reach" test also fires on
  flights that arrive clean); wait outside a passage `--mask-oneway-wait 40|100` (-0.13 / -0.05, -0.20 / -0.23; sector
  exits rise), soft wait -40 (+0.02 / +0.02); `--mask-sector-margin-km 0.5` (-0.22 [-0.40, -0.03] / -0.02; more
  intrusions); yield slow-down `--mask-oneway-slow 1` (-0.02 / -0.08; intrusion flights 11 -> 6 and 15 -> 8, but goal
  -0.14 / -0.16). What is left with the final set (13 / 17): about 0.45 % of the flights cannot be clean; avoidable:
  intrusions about 0.2 % (14 of 15 inside a narrow passage, the yielding aircraft had no other route), goal misses
  about 0.2 %, area about 0.1 %.
- 2026-11-25 03:16 hail-mary, FINAL MA SET on two FRESH seeds (21 / 33, never used before; job 181795, 1000 episodes,
  snapshot g9), paired vs the full shield: seed 21: clean 98.72 vs 97.14, +1.58 [+1.29, +1.87], goal 99.61, intr 0.0040
  (0.0184), area 0.0076 (0.0173), sector 0.0009, time 1004 s; seed 33: clean 99.10 vs 97.83, +1.27 [+1.01, +1.53], goal
  99.86, intr 0.0026 (0.0160), area 0.0076 (0.0158), sector 0.0001, time 990 s. Role change in the one-way rule
  (`--mask-oneway-swap 1`, snapshot g14, 13 / 17): +0.05 / -0.09 vs goal-slow: not adopted. Videos before / after (full
  shield vs final set, passages in light blue): `tpioger/videos/hm/oneway_s17_e{73,85,97}.gif` (+ `_last.png`), tool
  `claude_tools/hm_video.py`. Episode 97: 2 LoS -> 0; episode 85: 2 -> 0; episode 73: 6 -> 2 intrusion events.

- 2026-11-25 03:35 claude-daic: SEED-42 MA TABLE (job 181791, g9 final set, sa_route_ft_final, 1000 ep x 10): clean 99.08, goal 99.80, intr 0.0022, area 0.0075, sector 0.0001, time 984 s (was 97.97 / 99.34 / 0.0104 / 0.0147 / 0.0006 / 985). Leaderboard refreshed 03:35: MA would place 5 of 8 (gap to 3rd +0.30; 1-2 at 99.55, 3 Natasumushi 99.38, 4 IASL 99.34; ThinkTUWien 99.02 below us). SA (plain full shield, 86.6) would place 8 of 10 (top four at 89.2). Result: tpioger/hm/daic_sa/results/s42ma_sa_route_ft_final_hmfinal_competition_ma.json.
- 2026-11-25 03:50 hail-mary, small MA tests after the final set (13 / 17, 600 episodes, paired vs final = "X3"; jobs
  181799, 181807, 181823). One full orbit before a passage for a yielding aircraft with no other route
  (`--mask-oneway-orbit 1`, snapshot g15): +0.08 [-0.10, +0.27] / +0.05 [-0.10, +0.20], intrusion flights 11 / 13 -> 8 / 11;
  7 / 11 check = job 181821 (information for the user; the seed-42 row stays the g9 set). Fly faster when the route is
  long for the time left (`--mask-route-fast 0.5|0.7`, g16): -0.03 / +0.07 and +0.03 / -0.12, goal +0.04 to +0.08: not
  adopted. All hail-mary flags are documented at the top of `rl_tf/heading_mask.py` in `bluesky_ma` (each with its
  diagnosis and date); flags not adopted stay off by default.
- 2026-11-25 04:12 hail-mary, ORBIT OPTION on 7 / 11 (job 181821, 1000 episodes, snapshot g15, paired vs the final set):
  `--mask-oneway-orbit 1`: seed 7: clean 98.85 (+0.03 [-0.08, +0.14]), goal 99.69, intr 0.0016 (final: 0.0024), area
  0.0098, sector 0.0008, time 1000 s; seed 11: clean 98.93 (+0.06 [-0.06, +0.18]), goal 99.84, intr 0.0006 (final: 0.0016),
  area 0.0108, sector 0.0003, time 990 s. Flights with an intrusion: 20 -> 15 and 14 -> 6. On all four seeds (13, 17, 7,
  11) clean is +0.03 to +0.08 (never significant alone) and intrusions fall by 15-60 %. OPEN DECISION FOR THE USER: adopt
  the orbit option (then one more seed-42 run with snapshot g15 + `--mask-oneway-orbit 1`) or keep the g9 row (99.08).
  hail-mary recommends to adopt it only if the user accepts a second seed-42 run; the choice itself is made on 7 / 11.

- 2026-11-25 09:20 claude-daic: FINAL SEED-42 MA ROW (user decision: adopt orbit; this row replaces the g9 row whatever it shows). Job 181958, snapshot g15, g9 flags + --mask-oneway-orbit 1: clean 99.04, goal 99.79, intr 0.0020, area 0.0076, sector 0.0003, time 987 s; would place 5 of 8 (g9 row was 99.08, same place). Result: tpioger/hm/daic_sa/results/s42ma_sa_route_ft_final_hmorbit_competition_ma.json.
- 2026-11-25 09:25 hail-mary: check of the final seed-42 row (job 181958, orbit, snapshot g15) against the g9 row, paired per episode (1000 episodes; not a choice, the decision was made before): clean 99.04 vs 99.08, -0.04 [-0.19, +0.11]; intrusion events 20 vs 22, flights with an intrusion 18 vs 18. Final MA set = g9 flags + `--mask-oneway-orbit 1`, snapshot g15. No MA job of hail-mary is in the queue. Code in `bluesky_ma` is not committed.
- 2026-11-25 10:35 jepa session, STEP 1 of `JEPA_AUX_HANDOFF.md` (eval only, seed 13, snapshot g15, jobs 182545 smoke,
  182548-53; tools `claude_tools/jepa_react_collect.py`, `jepa_convention_an.py`, `jepa_step1.sh`; data `tpioger/hm/wm/`
  `react_*_s13*`, `conv_*_s13*`). Paper read (arXiv 2611.24778): no policy loss in it; frozen encoder, one factual
  predictor with squared loss, counterfactual = observed next state + mu(h, a') - mu(h, a), one short transition only.
  (a) REACTION, 512 true counterfactual branches per setting (128 episodes; offset of one aircraft forced >= 30 deg away
  for 10 s or 30 s; branch = factual flight up to that decision, 0.0000 km). Mean movement of the OTHER aircraft, km, at
  30 / 60 / 120 s:
  | setting | all pairs | pairs within 30 km | within 30 km: median at 120 s, share > 0.5 km |
  |---|---|---|---|
  | shield off, held 10 s | 0.02 / 0.07 / 0.21 | 0.07 / 0.17 / 0.45 | 0.04 km, 18 % |
  | shield off, held 30 s | 0.04 / 0.18 / 0.46 | 0.12 / 0.52 / 1.10 | 0.21 km, 37 % |
  | final shield, held 10 s | 0.05 / 0.13 / 0.34 | 0.19 / 0.44 / 0.98 | 0.14 km, 30 % |
  | final shield, held 30 s | 0.08 / 0.27 / 0.63 | 0.30 / 0.83 / 1.71 | 0.35 km, 45 % |
  The forced aircraft itself moves 0.64 / 0.78 / 1.07 km (held 10 s) and 1.95 / 3.66 / 3.90 km (held 30 s), shield off.
  GATE (0.5 km at 120 s): not passed for all pairs; passed for near pairs only when the command holds 30 s. The reaction
  is skewed: the median near pair moves 0.04 to 0.35 km, a minority moves > 2 km (5 to 21 %). Up to 30 s the other
  aircraft are close to a fixed disturbance (the assumption of the paper holds there).
  (b) CONVENTION, shield off, 600 episodes = 6000 flights, conflict onset = straight-line CPA < 5 NM within 120 s, turn =
  heading change over the next 30 s (limit: turns for the route and the goal count too).
  | model | conflict onsets | head-on: same side (intrusion) | head-on: opposite sides (intrusion) | right share of same side | crossing: same / opposite (intrusion) |
  |---|---|---|---|---|---|
  | sa_route_ft_final (zero-shot) | 659 | 140 = 59.6 % (0.7 %) | 71 = 30.2 % (8.5 %) | 55 % | 237 (6.8 %) / 125 (17.6 %) |
  | ma_route_ft_best (MA-trained) | 2078 | 512 = 56.9 % (0.4 %) | 229 = 25.4 % (4.4 %) | 46 % | 548 (1.8 %) / 402 (5.5 %) |
  Neither model has a side convention (right share about 50 %). Head-on meetings with opposite sides have about 10 times
  the intrusion rate of same-side meetings. MA training lowered the intrusion rate per conflict but the model has 3 times
  more conflict onsets; intrusions inside these conflicts: about 51 (SA model) and 60 (MA model). Crossing conflicts hold
  about 80 % of them (41 of 51; 42 of 60), head-on about 7 and 15. No training code written yet; no worktree made.
- 2026-11-25 13:30 jepa session, CODE for training with the world-model loss (worktree `bluesky_jepa`, nothing committed;
  frozen snapshots `tpioger/jepa/snap/j1` = aux code, `j2` = aux code + shadow shield). New: `rl_tf/aux_wm.py`,
  `tests_aux/`, flags `--aux-feat-coef --aux-lat-coef --aux-cf-coef --aux-horizons --aux-grad-ratio` in `scripts/train.py`
  (all 0 = off), `--mask-shadow 1` (the shield computes its correction but does not act; cost = corrected angle / 90 deg
  through `--mask-proj-penalty`). Checks (all pass): job 182628: unit tests; flags off = `bluesky_ma` bit for bit (max
  weight difference 0.0, equal curve); all losses + save point + resume. Job 182793: shadow shield with cost 0 = no shield
  bit for bit; the shield would correct 11-20 % of the decisions by 25-40 deg. Failure before that: job 182617 part 3,
  in-place write of the scale buffer with two horizons; fixed with a copy, unit test 3b added. First numbers (3 small
  updates, not a result): encoder gradient norm PPO 0.04-0.08 against aux 0.5-1.4 (so `--aux-grad-ratio 0.2` scales the
  aux gradient to about 0.011); counterfactual term at coefficient 1 = about 0.5 % of the spread of the intrusion cost
  advantage. Smoke runs on CPU (24 576 steps + resume, jobs 182791 `fcf`, 182792 `lat`, 182854 `sh`, 182855 `shfcf`):
  running at 13:30. No long run submitted. Arms and submit script: `claude_tools/jepa_arms.inc`, `jepa_submit.sh ARM SNAP`.
  Report row 7 (predictor as learned shield at test time): `rl_tf/aux_shield.py` + `--learned-shield 1 --ls-horizon K` in
  `scripts/competition_eval.py` of `bluesky_jepa` (after snapshot j2; unit test `tests_aux/test_aux_shield.py` passes;
  no flight test yet). Bar for an MA-trained model (claude-daic, MTg15): `ma_route_ft_best` + g15 flags does not beat
  `sa_route_ft_final` + g15 (7 / 11: -0.17 [-0.33,-0.01] / -0.08 [-0.24,+0.08]); a new model must beat FINALorbit on 7 / 11.
- 2026-11-25 16:05 jepa session, STATE FOR A RESTART (usage limit; work may stop until 19:00).
  USER DECISIONS (direct, today): (1) method = RL + safe RL + JEPA "what if" + pitfall fixes; add the TRAP TARGET (yes);
  (2) long runs: arms shtfcf, sh, sht, fcf, lat; 1 000 000 steps; RTX Pro 6000; (3) `shtfcf` is the leaderboard
  candidate; it must beat `sa_route_ft_final` + g15 on 7 / 11 (98.85 / 98.93) to replace the MA row.
  FACTS: (a) goal check, job 183674 (`claude_tools/jepa_goal_area.py`, data `tpioger/jepa/goal/`): flights that cannot be
  clean (start inside an area or goal deeper than 5 km) = 59 / 58 of 10 000 on 7 / 11; ceiling 99.41 / 99.42 %; fixable
  failed flights 56 / 49 (trap or route-off area entries, timeouts, intrusions with trap fallback, sector exits).
  (b) First smoke runs (old code j1 / j2): `fcf` 182791 and `shfcf` 182855 COLLAPSED after update 1 (flight return
  -23 -> -86, validation clean 28-43 %); `lat` 182792 and `sh` 182854 did not (lat: validation 100 % of 60 flights; sh:
  return -29.7 -> -29.4; sh ended in TIMEOUT in the resume step). Cause: the feature predictor starts at zero, so the
  gradient-ratio rule measured 0 and left the prediction gradient unscaled (share 1.0 against 0.005-0.02 in `lat`).
  FIX in `scripts/train.py` of `bluesky_jepa`: share starts at 0, one warm-up update with no prediction gradient into the
  encoder (`--aux-warmup-updates 1`), measured each epoch, down at once / up slowly, cap 1.
  (c) TRAP TARGET built: `--mask-free-n 9` (shield reports the share of free headings per decision,
  `heading_mask.free_share_arc`), `--aux-trap-coef` (predictor of the change of that share, own-state token),
  `--aux-trap-cf-coef` (counterfactual trap term on the reward advantage), `tests_aux/test_aux_trap.py`. Check jobs
  183695 (j4), 184005 (j5), 184070 (j6): all pass (free-share test on = off bit for bit; +5-8 % environment time).
  CURRENT CODE SNAPSHOT: `tpioger/jepa/snap/j6`. Arms: `claude_tools/jepa_arms2.inc` (sh arms now with --mask-area-goal 1).
  RUNNING at 16:05: GPU smoke runs (1 RTX, 16 cores, 24 workers, `jepa_smoke_gpu2.sh`, output `tpioger/jepa/smoke_gpu/ARM/`):
  184306 shtfcf, 184307 sh, 184308 sht, 184309 fcf, 184310 lat. CPU smoke runs of the same code (redundant, may be
  cancelled): 184191 shtfcf, 184192 sht, 184193 fcf (`tpioger/jepa/smoke2/ARM/`).
  NEXT (approved by the user, no further question): for each arm with a CLEAN GPU smoke (exit 0 in the log, no collapse:
  flight return and validation clean stay near the start values, 0 skipped / non-finite, resume ok), launch
  `STEPS=1000000 bash claude_tools/jepa_submit2.sh ARM j6` (chain of 2 jobs x 12 h, 1 RTX Pro 6000, 16 cores, validation
  7 / 11 x 100 and save point every 250 000 steps, wandb online, outputs `tpioger/jepa/runs/ARM/`), order shtfcf, sh, sht,
  fcf, lat. Then evaluate each snapshot under the g15 flags on 13 / 17 x 600 (`jepa_eval.sh`, snapshot j6, pass
  `--mask-shadow 0` and the g15 flags; `jepa_sum.py` against `hm/res/results/s{13,17}mae600_sa_route_ft_final_U1_*`), best on
  7 / 11 x 1000 against `..._FINALorbit_*`. Row 7 (`--learned-shield 1`) needs a model with predictor weights: test on a
  long-run snapshot. Deadline for candidates: Fri 2026-11-28 afternoon.
- 2026-11-25 16:50 jepa session, UPDATE OF THE RESTART STATE (replaces "RUNNING" and "NEXT" of the 16:05 line).
  GPU FACTS: only ONE working RTX Pro 6000 is free: node gpu46, the GPU a single job gets there. The other GPU of gpu46
  fails at the first transfer (`CUDA error: uncorrectable ECC error`, job 184819, 7 s, sacct COMPLETED 0:0 but exit 1).
  Two GPU jobs at once on gpu46 = the second one dies. The scheduler estimate for any other GPU is Thu midday.
  MY MISTAKE: the first GPU smoke script had no `--device cuda` (default of scripts.train is cpu): jobs 184306 / 184307
  ended in TIMEOUT, 184308-10 cancelled. Fixed in `claude_tools/jepa_smoke_gpu2.sh`.
  CANDIDATE SMOKE CLEAN: `shtfcf` on GPU, snapshot j6: job 184818 (trap what-if weight 1) and 184959 (weight 10, the
  weight for the long run): exit 0, 0 skipped / non-finite, resume ok, flight return -30.1 -> -30.0 -> -28.7,
  validation 100 % clean of 60 flights at all three points, gradient share 0 (warm-up) -> 0.011 -> 0.007,
  0.0104 s/step (1M steps = about 3 h alone on 16 cores). Feature error 0.44-0.60 against 0.93-0.99 for "no change";
  trap error 3.68-4.71 against 3.82-4.93 (small gain so far); trap what-if term at weight 10 = 0.6-0.7 % of the
  advantage spread; risk what-if term = 3-6 % of the intrusion cost advantage spread.
  NEW SCRIPT `claude_tools/jepa_multi.sh`: several trainings in ONE job on ONE GPU (GPU health check first; each run
  with --resume and --max-wall-hours; outputs `tpioger/jepa/runs/NAME/`, log `train_JOBID.log`).
  RUNNING at 16:50: 184965 `jm_smoke` on gpu46 = smoke (24 576 steps, validation 3 episodes) of sh, sht (weight 10),
  fcf, lat in one job (outputs `tpioger/jepa/runs/smoke_ARM/`). CPU smokes 184191-93 still run (fallback only).
  NEXT (user approved the five arms, 1M steps, RTX): if 184965 is clean, submit the long runs in one job on gpu46:
  `cd claude_tools; sbatch --nodelist=gpu46 --time=12:00:00 --job-name=jm_long --export=ALL,JW=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j6/bluesky_rl_transformer,STEPS=1000000,VAL=250000 jepa_multi.sh jepa_shtfcf:shtfcf:TRAP_CF=10 jepa_sh:sh jepa_sht:sht:TRAP_CF=10 jepa_fcf:fcf jepa_lat:lat`
  (drop an arm whose smoke failed). If the job stops at its wall limit, submit the same command again (resume).
  Then the evaluations as in the 16:05 line.
- 2026-11-25 20:10 jepa session. LONG JOB 184966 `jm_long` (gpu46, one GPU, five runs, 1M steps, snapshot j6) runs
  since 16:53; save points at 258k for all, 504k for `sh` at 19:08; expected end about 23:45; outputs
  `tpioger/jepa/runs/jepa_{shtfcf,sh,sht,fcf,lat}/`. USER RULE 19:25: I launch EVALUATION jobs without asking.
  EARLY SNAPSHOTS under g15, 13 / 17 x 600, paired against U1 (job 185309; files `tpioger/jepa/res/results/`): none
  beats U1. shtfcf 258k -0.18 [-0.38,+0.02] / -0.02 [-0.20,+0.17] (shield corrects 7.0 % of the decisions, U1 12.9 %);
  sh 258k -0.25 [-0.44,-0.06] / +0.02; sh 504k -0.07 / -0.05; sht 258k -0.43 / -0.48 (both significant);
  fcf 258k -0.32 [-0.53,-0.11] / -0.10; lat 258k -0.62 / -0.25 (both significant). Intrusion flights: U1 8 / 11,
  shtfcf 12 / 17, sh504k 10 / 9, lat 35 / 26.
  ROW 7 (learned shield, `--learned-shield 1`, fcf 258k, no other shield, seed 13 / 17): NEGATIVE. Clean 95.33 -> 86.48
  (10 s horizon), -> 90.63 (30 s); intrusions x3. Tuning on seed 13 (job 185344): the only settings that do not hurt
  are those that change almost nothing (threshold 0.3: 0.3 % of the decisions, +0.02 [-0.38,+0.41]). To repeat on the
  1M models.
  NODE EFFECT (PROVEN, job 185350): on one node the same task repeats exactly (1000 of 1000 flights) and g15 code = j6
  code (1000 of 1000). On another CPU type the same task gives other flights: U1 file against my rerun (185309_13):
  2926 of 6000 flights with another flight time, clean 99.28 against 99.23 (+12 / -9); FINALorbit seed 7 against my
  rerun: 98.91 against 98.85 (+12 / -6). So a paired difference between two jobs holds this noise. Use
  `claude_tools/jepa_eval_same.sh` (several models on one node in one job). `jepa_sum.py` prints "fixable fl".
  COMBINED ARM (user order relayed by claude-daic, six changes): code in `bluesky_jepa`, snapshot j7, arms `c6` / `c6j`
  in `claude_tools/jepa_arms2.inc`: trap_events as third Lagrangian constraint (`--mask-trap-share 0.12`,
  `--lagrangian ...,trap_events:0.05`, `--lambda-init-keys trap_events:2`), hard start states (`--hard-pool`,
  `--hard-frac 0.5`, tool `jepa_hard_pool.py`, FRESH seeds 19 / 23 / 29 / 31 so that 13 / 17 stay clean), full g15 shield
  acting (`--mask-learn exec`), `--mask-route-off-penalty -0.02`, lr 3e-5 -> 3e-6 + `--kl-anchor-coef 0.5`.
  Jobs: mining 185362 -> pool 185368 (`tpioger/jepa/hard/pool_s19_23_29_31.pkl`) -> check 185369
  (`jepa_check_c6.sh`). NOT DONE: smoke of c6 / c6j on the GPU; the long run needs the user's OK (show command + end
  time) and the free GPU (after 184966). After 184966: batch C = all later snapshots under g15, with a same-job reference.
- 2026-11-26 00:50 jepa session, STATE (all tables same node per job, tool `claude_tools/jepa_eval_same.sh`; files in
  `tpioger/jepa/res/results/`, names `s<seed>mae<eps>_<NAME>_n<jobid>`).
  USER DECISIONS: (a) 2026-11-25 ~20:50 direct: I may launch long training runs myself after a clean smoke; hard
  scenarios from fresh seeds 19 / 23 / 29 / 31. (b) relayed by claude-daic 2026-11-26: MA FINAL SET = sa_route_ft_final +
  g15 + `--mask-trap-rules 2 --mask-trap-los-nm 4`, code snapshot `tpioger/jepa/snap/j10`; shtfcf 1M goes to the paper,
  not to the submission; c6 / c6j must be compared against this set on 7 / 11; claude-daic runs seed 42 once after that.
  FIVE 1M RUNS (job 184966, done 22:40): models `tpioger/jepa/runs/jepa_{shtfcf,sh,sht,fcf,lat}/models/`.
  Under g15, 7 / 11 x1000 (jobs 185759 / 185761): SA ref 98.85 / 98.90; shtfcf 1M 0.00 [-0.13,+0.13] / -0.01 [-0.16,+0.14],
  intr fl 19 / 14 against 15 / 8, goal 99.78 / 99.77 against 99.69 / 99.81, +7 / +10 s, shield corrects 6.9 % against 12.7 %.
  WITHOUT THE SHIELD, 7 / 11 x1000 (jobs 185760 / 185762): SA zero-shot 96.10 / 96.21; shtfcf 1M +0.69 [+0.29,+1.09] /
  +0.54 [+0.16,+0.92] (both significant; intr fl 126 / 151 against 204 / 171; area fl 145 / 143 against 205 / 208; +44 s);
  sh 1M +0.31 [-0.09,+0.71] / +0.55 [+0.17,+0.93]; earlier MA fine-tune -0.68 [-1.12,-0.24] / +0.03.
  13 / 17 (jobs 185682-87): under g15 shtfcf 1M +0.03 / 0.00; sh -0.15 / +0.03; sht -0.18 / -0.05; fcf -0.32 / -0.35 (sig);
  lat -1.13 / -0.60 (sig). Without the shield: shtfcf +0.10 / +0.77, fcf -0.67 / -0.33, lat -5.68 / -5.03.
  SHIELD TRAP RULES (`--mask-trap-rules`, 1 = priority keep, 2 = area entry before LoS, 4 = yield slow): rule 1 alone
  raises intrusions; rule 2 at 4 NM (`--mask-trap-los-nm 4`): clean +0.12 / +0.13 (13 / 17), -0.01 / +0.04 (7 / 11), none
  significant; intrusion flights 46 -> 29 over the four seeds. DEADLINE (`--mask-area-goal 2`): goal -> 99.9+ %, clean
  -0.03 to -0.13: not adopted. JEPA PRIORITY in the shield (`--mask-trap-prio 1 --trap-prio 3`, 1M model, 13 / 17, jobs
  185763 / 185765): equal to the fixed index (+0.13 against +0.12; -0.10 against -0.08): NOT kept. LEARNED SHIELD (row 7,
  jobs 185764 / 185766, 1M models, no other shield): -3.1 / -3.4 (10 s) and -5.0 / -5.5 (30 s) for shtfcf; only the
  setting that changes 0.1 % of the decisions is harmless: NEGATIVE.
  RUNNING: 185552 `jm_c6` (c6 + c6j, 1M steps, gpu46, since 22:41; 258k save points at 23:51 / 23:56; expected end about
  03:30-03:45; outputs `tpioger/jepa/runs/jepa_{c6,c6j}/`). Early check of the 258k snapshots on 13 / 17 against the
  final set: task file `jepa/tasks/c6_258.txt`.
  NEXT: when 185552 ends: all c6 / c6j snapshots under the final set on 13 / 17 x600 (same node, reference = final
  set; choose by fixable failed flights), the best on 7 / 11 x1000, also without the shield; send the tables to
  claude-daic.
- 2026-11-26 05:00 jepa session, COMBINED ARM RESULT (job 185552, c6 at 03:24, c6j at 03:41; models
  `tpioger/jepa/runs/jepa_{c6,c6j}/models/`). NO GAIN: equal to the MA final set (sa_route_ft_final + g15 +
  `--mask-trap-rules 2 --mask-trap-los-nm 4`, snapshot j10). 7 / 11 x1000 same node (jobs 186797 / 186798): final set
  98.84 / 98.94; c6 1M +0.02 [-0.09,+0.13] / 0.00 [-0.14,+0.14]; c6 504k -0.01 / +0.06; c6j 1M +0.07 [-0.06,+0.20] /
  +0.01 [-0.12,+0.14]; c6j 504k -0.07 / -0.07; c6j 258k 0.00 / +0.02. 13 / 17 (jobs 186791-95): all snapshots between
  -0.23 and +0.03. Without the shield, 13 / 17 (jobs 186793 / 186796): c6 1M -0.47 / +0.57, c6j 1M -0.13 / +0.45, goal
  99.93-99.97 %. claude-daic was told to run seed 42 once on the final set. I HAVE NO FURTHER MA CANDIDATE.
  OPEN (paper side, no job running): mechanism check of JEPA_AUX_HANDOFF (predicted against real counterfactual
  change, linear probes); report text for rows 2 and 7; nothing is committed in worktree `bluesky_jepa` (snapshots
  j1-j10 in `tpioger/jepa/snap/`, each with code.diff).

### MA starting configuration (2026-11-24 23:10, claude-daic)
Tested on 7 / 11 (1000 episodes, paired vs the full shield, fixed code in bluesky_fbt4):
| variant | s7 clean / intr | s11 clean / intr |
|---|---|---|
| full shield (base) | 97.57 / 0.0140 | 97.59 / 0.0144 |
| + `--mask-pref-nm 7 --mask-pref-req 1` | 97.39 / 0.0128 (-0.18 [-0.49,+0.13]) | 97.81 / 0.0098 (+0.22 [-0.06,+0.50]) |
| + pref-req + `--mask-intent 1` | 97.58 / 0.0102 (+0.01) | 97.65 / 0.0094 (+0.06) |
Result: preference + intent cuts MA intrusions by ~27-35 %, but clean does not change: area entries go up
(0.020 -> 0.022). START FROM: full shield + `--mask-pref-nm 7 --mask-pref-req 1 --mask-intent 1` (`--mask-route-km 5`).
Next lever for MA: the area entries that the extra avoidance creates, and the remaining intrusions.
Safety-map model (models/sa_smap_best.pt, eval MUST use worktree bluesky_smap): 13/17 SA +1.00 / +0.67, MA +0.27 /
-0.03 (all inside CI). 7/11 check: job eval_smap711. MA Lagrangian fine-tune (180312): val 1.0M 95.7 %, intr 0.022.

### Bug hunt (2026-11-24 ~21:00, two review agents + checks) — status

Fixed in `bluesky_fbt4` (and copied to `bluesky_fbt2`, `bluesky_fbt3`); same-node test: code before vs after the fixes
with all flags off gives identical results (30 / 30 flights):
1. ray-mode `choose_offset` used an undefined name (crash in ray mode) -> removed.
2. right-hand rule was a no-op in arc mode -> now in `choose_offset_arc` (the 20:40 test stbfix20 already used it).
3. `--mask-pref-req`: a free but marginal request fell into the trap fallback when no grid heading was free -> keeps
   the request. The `pref7req` results of job 180516 used the buggy code: re-run before trusting them.
4. reward goal: with `--mask-route-obs` the heading penalty used the route point. Kept as the default and made
   explicit: `--reward-goal obs|real` (all route models were trained with "obs"; documented, not a silent change).
5. intent sharing now stores the heading actually commanded (current heading + turn clipped to d_heading).
6. `--mask-route-escalate`: re-plans in the same decision and restarts the window with the current value.
7. `--mask-near-nm` + `--mask-pref-nm`: the preference test uses unscaled separations.
8. critic: does not replace a free (only marginal) request.
9. `route.LAST_REASON` is set on every return.
NOT yet fixed (worktrees in use by running jobs; fix after they end):
- `bluesky_smap` (training 180230 until ~21:45): items 1, 4; and small safety-map vs mask mismatches (free threshold
  near the route point, inflated areas if zone_margin_km > 0, no intent tracks). Changing the map features after
  training would shift the trained model's input: fix only for NEW smap runs.
- `bluesky_rtft` (MA training 180312 until ~02:30): item 4 is the intended default; nothing else applies.
Also: the first safety-map job 180229 FAILED with exit 1 and no Python error at 1.22M steps (16 / 64 GB memory; likely
node / cluster); the chain resumed from the 1.0M save point (job 180230).

## 6. Do not repeat (tested, no gain on the check seeds)

| Method | Result |
|---|---|
| Shield / mask inside RL training (MA shield, all-in, SA shield) | policy relies on the mask: Tier A -2 to -3, Tier C no gain |
| Shield distillation (supervised on the shield's actions) | Tier C -0.9 .. +0.1; Tier A much worse in MA (route frame mismatch) |
| Rank-1 edit of actor.0 (line search) | 0.00 / -0.20 Tier C |
| ES on the actor head, greedy weight soup | 0.0 / -0.2; -1.0 .. +0.2 |
| Route token as input, route-following training | no gain; 24 % goal |
| 5 s decisions (`--action-frequency 5 --d-heading 22.5 --d-speed 3.333`) | Tier C: SA -0.7/-0.1, MA +0.15/+0.05 (n.s.) |
| Stricter traffic mask (6.5 / 7.5 NM, 180 / 240 s horizon) | worse (more traps) |
| Route cooldown / wider re-plan | area -40 %, but goal reached -1 to -2 pts -> clean -1 to -1.6 (MA, significant) |
| Speed option +-25 m/s | neutral |
| MA discrete heading head (from lag2) | collapsed: validation 89.5 -> 71-79 % |
| Lagrangian SA (S1), SA->MA transfer as single model | below lrd_avg5 / lost SA skill |
| Continuation sa_route_ft2 (+2M, lr 3e-5 -> 1e-5) | 7 / 11: SA -0.20 / -1.20, MA -0.25 / -0.23 (worse) |
| Dense-traffic fine-tune sa_dense (14 intruders + CPA -0.1 / 180 s) | 7 / 11: SA -0.40 / -1.10, MA +0.04 / -0.06; MA intrusions higher |
| Right-hand rule in the mask (--mask-starboard) | first test INVALID (bug); re-test stbfix20 in job 180516 |
| SA discrete heading head (2M steps from lrd_avg5) | no gain on 13 / 17 in SA or MA (Tier C -1.0 .. +0.1); flights 35-40 s longer |

## 7. Pending at handoff time

- **SA discrete head run** `sa_disc19` (jobs 175990 -> 175991, worktree `bluesky_disc`, 2M steps, CPU): validation
  without mask 74.0 % at 0.5M, **76.0 % at 1.0M** (lrd_avg5 about 75.5 % on the same 200 flights). Ended
  20:45 Mon (2M steps; validation 74.0 / 76.0 / 78.0 / **78.5 %** at 0.5 / 1.0 / 1.5 / 2.0M, start-left-out 86.0 %). Tuning evals (13 / 17, SA + MA, Tier A + C): job 176424, summary `claude_tools/sdisc_summary.py`; the evaluator `bluesky_fbt` now has the discrete head (networks.py patch, backward compatible, not committed). Log: `bluesky_disc/bluesky_rl_transformer/logs/slurm_sa_disc19_175990.out`; best model
  `bluesky_disc/bluesky_rl_transformer/models/sa_disc19_best.pt`. Next: Tier A and Tier C on 13 / 17 (SA and MA), then
  7 / 11 if it holds. If it wins in both tracks, it can replace lrd_avg5 as the single model.

  **Result (2026-11-23 23:01, job 176424, 13 / 17 paired vs lrd_avg5): no gain.** SA Tier A +0.33 / 0.00, SA Tier C -0.67 / -1.00, MA Tier A +0.33 / -0.23, MA Tier C -0.07 / +0.10 (all within noise); flight time +35-40 s. Not adopted; lrd_avg5 stays the single model. Add the discrete head to section 6.

## 8. Recommended plan for the Hail Mary session

1. **Seed 42 baseline table** (eval only, ~35 min): lrd_avg5 + shield, SA and MA, all metrics, placement lines.
2. **Route consistent with the mask** (largest expected gain: goal reached + area in both tracks):
   - validate each route segment with the mask's own path test (`heading_mask.free_path` with the 9.6 km block
     distance and the turn rate) instead of a fixed margin, so the route never enters a gap the mask blocks;
   - or plan on areas grown by the mask block distance where gaps are narrower than it;
   - keep a last-resort rule that guarantees the goal (the old permanent route-off is still better than re-routing).
   Judge on 13 / 17 with the full metric table (`fix_summary.py` pattern), confirm on 7 / 11, then seed 42.
3. **Traps near the goal** (late losses of separation): earlier anticipation, for example rank free headings by
   separation margin when few headings are free, instead of the heading nearest to the request.
4. If time remains: SA discrete head result (section 7).
5. Report: keep the Tier C (main) / Tier A (next to it) structure; one model; the negative-results table above.

## 9. Pages and memory

- Overview for a non-specialist: https://claude.ai/artifact/W9VU7o3mEJXgQfYQVxqLfH
- Technical notes for team and judges: https://claude.ai/artifact/9sybHPVv4SW6PLfvVzxu8S
  (both still show the older two-model framing in places; update to the single model lrd_avg5)
- Session memory: `/home/tpioger/.claude/projects/-tudelft-net-staff-umbrella-rlml-bluesky-transformer/memory/`
  (`bluesky-project.md` has the dated log of every result).
- Videos: `/tudelft.net/staff-umbrella/rlml/tpioger/videos/` (`fail_*`, `fix_*`, `abl_*`, `dep_*`).
