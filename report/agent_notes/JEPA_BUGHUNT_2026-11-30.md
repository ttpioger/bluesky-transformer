# Bug hunt of the JEPA code, read-only (2026-11-30)

Request: report session (claude-daic), for the user. Scope: snapshot `tpioger/jepa/snap/j6` (MA arms sh, sht, shtfcf,
fcf, lat) and `tpioger/jepa/snap/sj2` (arm sah2s). Method: code reading, the stored model files, the training curves
(`runs/jepa_*/results/*_summary.json`) and the stored evaluation files (`res/results/`). No file of a snapshot was
changed. No job ran (one short check was refused by the permission system; command in section 3).
Paths below are relative to `snap/j6/bluesky_rl_transformer/` if not stated.

## 1. Result in one line per point

| # | Point | Result |
|---|---|---|
| 1 | Target alignment | OK. No bug found. |
| 2 | Slow copy (lat) | Code OK. Limit: the latent target collapsed in training (see 2.2). |
| 3 | `--aux-grad-ratio` | OK, not 0 % and not 100 %. Wording: the share is "at most 20 %", median 10 to 15 %. |
| 4 | Counterfactual terms | OK (sign, scaling, advantage, no leak). Both terms are small: about 3 to 5 % of the advantage. |
| 5 | Shadow shield | Training OK. Cost OK. FINDING: with `--heading-mask 0`, two goal rules stay on for sh, sht, shtfcf (see 3). |
| 6 | Checkpoint | OK. Plain policy, 790 853 weights, strict load, trained weights. |
| 7 | Report claim | The numbers hold (12.8 % -> 6.9 %, same shield settings for all models). Three wording limits (see 4). |

## 2. Details of the points with no bug

### 2.1 Point 1, target alignment: OK
- Rows are matched by aircraft id: `rl_tf/aux_wm.py:68` (`match_rows`). The worker sends the id of each row with the
  same order rule as the encoder input: `rl_tf/envs.py:1463-1487` against `rl_tf/lidar.py:240-243` (stable sort by
  distance, same range limit, first K).
- No target across a reset: `rl_tf/aux_wm.py:82` (`pair_valid`) rejects a pair if an environment end lies in the steps
  t .. t+k-1 or if t+k is after the rollout. The end flag is set for all aircraft: `rl_tf/envs.py:1543`.
- Absent aircraft and empty rows are masked: `rl_tf/aux_wm.py:177` (real-row flag, matched row, valid pair).
- Flat index of the later decision: `scripts/train.py:666` (`te + E * k`); the clamp only touches invalid pairs.
- Trap target: both shares must be known: `scripts/train.py:594-596`.
- Note, no effect: an aircraft that ends its flight at step t has its terminal observation at t+1 with alive = True
  (`rl_tf/envs.py:1542`). The pair (t, t+1) then uses this real observation.
- sj2: `viol_targets`, `prog_targets`, `turn_targets` (`snap/sj2/.../rl_tf/aux_wm.py`) use the same end rule. OK.

### 2.2 Point 2, slow copy: code OK, target collapsed
- Copy with no gradient: `rl_tf/aux_wm.py:143-146`. Target from the slow copy under `no_grad`:
  `rl_tf/aux_wm.py:192-196`. Update after the optimizer step of each minibatch: `scripts/train.py:708-712`.
  The copy is made after the start weights are loaded (`scripts/train.py:344` then `:387`).
- Stored file of arm lat: the slow copy differs from the online encoder (relative distance 0.0098 at the end).
- Limit (design, not a code bug): `aux_wm.py` has no term against collapse (the VICReg terms are in `rl_tf/jepa.py`,
  which the training does not use). In arm lat the spread of the aircraft token outputs fell from 0.153 to 0.033
  and the loss fell from 0.82 to 0.005 ("no change" error 0.014). The target became almost constant.
  The no-shield clean rate of lat is 91.08 % (seed 13) and 90.70 % (seed 17) against 96.77 % and 95.73 % (SAref).

### 2.3 Point 3, gradient share: OK
- Code: `scripts/train.py:672-689`. The share is 0 in the first update (warm-up). Then the scale is
  ratio x (PPO gradient norm) / (prediction gradient norm), measured at the first minibatch of each epoch.
  The scale goes down at once and goes up in steps of 10 %. `part()` (`rl_tf/aux_wm.py:174`) scales only the
  gradient into the encoder; the predictors get the full gradient.
- Logged share (scale x grad_aux_enc / grad_ppo_enc), percentiles 5 / 50 / 95:
  sht 0.04 / 0.12 / 0.20; shtfcf 0.05 / 0.10 / 0.20; fcf 0.07 / 0.14 / 0.20; lat 0.06 / 0.13 / 0.20;
  sah2s 0.02 / 0.15 / 0.20.
- Wording for the report: "at most 20 % of the PPO gradient norm (median 10 to 15 %)", not "20 %".

### 2.4 Point 4, counterfactual terms: OK
- Sign: A = risk observed at t+1 minus the mean risk under other actions (`rl_tf/aux_wm.py:231`, `:270`).
  A > 0 makes the action worse: `c_adv[i_intr] += A_cf` (`scripts/train.py:633`), `adv = adv - A_tr` (`:621`).
- Scaling: both terms are multiplied by `--reward-scale` (`:618`, `:624`), as the costs (`:555`).
- Advantage: the risk term goes into the intrusion cost advantage (all MA arms have the Lagrangian with
  `intrusion_events`; the multiplier is 14 to 18, so the term is active). The trap term goes into the reward
  advantage. sah2s has no Lagrangian: both terms go into the reward advantage (`snap/sj2/.../train.py:777-779`).
- No leak: the terms use the observation of t+1 only inside the advantage, as the return does. Pairs across an
  environment end give 0.
- Size (training curves): the risk term is non-zero at 8 to 11 % of the decisions; multiplier x its std / std of
  the reward advantage = 16 x 0.0006 / 0.21 = about 5 %. The trap term: 0.007 / 0.21 = about 3 %.
- Coefficient: the model files of sht and shtfcf store `aux_trap_cf_coef 10.0` (default of the arm file: 1).
  The log named in the request (`logs/slurm_js2_shtfcf_184191.out`) is a short run (2 updates, trap term 1.0), not
  the log of the final model. I did not find the log of the final run; the curve is in
  `runs/jepa_shtfcf/results/jepa_shtfcf_summary.json`.
- sj2: residual rule OK (`snap/sj2/.../train.py:727`, `:747-749`): all what-if terms are 0 where the shield changed
  the heading. Minor: in `--mask-learn exec` only the executed heading is stored; a speed that the shield set is
  not stored (`rl_tf/envs.py:382`).

### 2.5 Point 6, checkpoint: OK
- `save_checkpoint` stores `policy.state_dict()` only; the predictors are in the separate key `aux_wm`
  (`rl_tf/networks.py:335`, `scripts/train.py:400-404`). `load_policy` loads strict (`rl_tf/networks.py:400-404`).
- All six model files: `n_params` 790 853 (state values 790 857 = weights + 4 values of the Fourier buffer).
- `jepa_shtfcf.pt` is equal to the evaluated file `jepa_shtfcf_ckpt/step_0001000008.pt`. The weights differ from
  the start model (relative change: encoder 13 %, actor 14 %).

## 3. Finding (point 5): `--heading-mask 0` does not switch off two goal rules for sh, sht, shtfcf

Shadow mode in training is correct: the policy heading and the policy speed fly (`rl_tf/envs.py:345`, `:378`), the
learner stores the policy action (`rl_tf/envs.py:1514`, projected = False), and the cost is the corrected angle / 90
degrees per decision plus the trap fallback (`rl_tf/envs.py:583-584`, `:1076-1079`).

Evaluation set C (shield on) is fair: the task lines give `--mask-shadow 0` and all shield flags, so the effective
settings are equal for all models (checked in the result files; only the stored reward weights differ, with no
effect on the flights).

Evaluation set A (`--heading-mask 0 --mask-free-n 0`): `scripts/competition_eval.py:59` starts from the training
flags of the model file and overrides only the given flags. For sh, sht and shtfcf the file stores
`mask_area_goal 1` and `mask_goal_slow 1`. Both rules are outside the `if mask` test:
- `rl_tf/envs.py:338-339` and `:1139`: the reference bearing goes to the approach point of a goal in or near an area.
  (This rule was also active in training.)
- `rl_tf/envs.py:370-375`: speed action -1 within 15 km of the goal if the goal is more than 40 degrees off the
  nose. In training the shadow line `:378` cancelled it. With `--heading-mask 0` it acts.

SAref, fcf and lat have both flags at 0. Thus the no-shield rows of sh, sht and shtfcf are not "policy only".

Effect on the results: the set-A differences of shtfcf against SAref (clean rate: seed 13 +0.10, seed 17 +0.77,
seed 7 +0.69, seed 11 +0.54, seed 42 +0.01 points) cannot be assigned to the training. The size of the rule effect
is not measured. Set C and the correction share (point 7) are not affected.

Check that measures it (about 25 minutes, 32 CPUs, snapshot j6, seed 13, 600 episodes, one node; not run):
task file with four lines, then `jepa_eval_same.sh`:
```
<shtfcf step_0001000008.pt> BH_A              --heading-mask 0 --mask-free-n 0
<shtfcf step_0001000008.pt> BH_A_noslow       --heading-mask 0 --mask-free-n 0 --mask-goal-slow 0
<shtfcf step_0001000008.pt> BH_A_noslow_noag  --heading-mask 0 --mask-free-n 0 --mask-goal-slow 0 --mask-area-goal 0
<sa_route_ft_final.pt>      BH_SAref_A        --heading-mask 0 --mask-free-n 0
sbatch --exclude="gpu12,gpu[30-56]" --time=01:00:00 --export=ALL,J_W=$T/jepa/snap/j6/bluesky_rl_transformer,J_TASKS=<file>,SEED=13,EPS=600 $T/claude_tools/jepa_eval_same.sh
```
Line 2 is the clean test (the rule never acted in training). Line 3 also removes a rule that the training had.

Other stored flag, equal in effect for all arms: `mask_route 1` (route reference, `rl_tf/envs.py:341`) also acts with
`--heading-mask 0`. It is part of the trained action mapping. In set A, SAref has `mask_route_km 3` and the
fine-tuned arms have 5; in set C all have 5.

SA arm sah2s: the effective shield settings of the SAH2s and SAref evaluations are equal (jobs 188850 to 188853).

## 4. Point 7, the report claim

Correction share (`projected_share`, set C, shield on, same settings):

| model | seed 13 | seed 17 | seed 7 | seed 11 | seed 42 |
|---|---|---|---|---|---|
| SAref | 12.8 % | 12.9 % | 12.7 % | 12.6 % | 12.8 % |
| sh | 10.0 % | 10.3 % | | | |
| sht | 7.6 % | 7.9 % | | | |
| shtfcf | 6.9 % | 7.0 % | 6.9 % | 6.7 % | 6.8 % |
| fcf | 13.2 % | 13.3 % | | | |
| lat | 13.5 % | 13.5 % | | | |

(Seeds 7, 11, 42: files `*_C_SAref_*` or `*_SA_TR2l4_*` and `*_C_shtfcf1M_*`; jobs 185759, 185761, 185919.)

The claim "12.8 % -> 6.9 %" is correct. Limits for the wording:
1. 6.9 % is the full method shtfcf. Shadow cost + trap target alone (sht) give 7.6 % (-41 %). The step from 7.6 to
   6.9 comes with the feature target and the risk term.
2. Each arm is one training run. The variance between training runs is not measured, so the step sht -> shtfcf
   (0.7 points) is not established. The steps 12.8 -> 10.0 -> 7.6 are large against the seed-to-seed spread of the
   evaluation (0.1 to 0.3 points).
3. "The JEPA targets alone (fcf, lat) do not" is correct for these two arms as built. It is not a general result:
   the latent target of lat collapsed (2.2), and the risk term of fcf is about 5 % of the advantage (2.4).
The clean rate with the shield does not rise with the lower correction share (seed 13: SAref 99.12 / 99.23 %,
shtfcf 99.15 %; seed 17: 98.90 / 98.97 % against 98.90 %).
