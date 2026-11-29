# Handoff: JEPA auxiliary loss in policy training (BlueSky-Gym, AI4REAL-NET)

Written 2026-11-25 by the `hail-mary` session. Competition deadline: **2026-11-30**.
Parent document: `tpioger/HAILMARY_HANDOFF.md` (rules in section 2, results in the status log).

## 0. Topic (user, 2026-11-25)

> JEPA during training: the policy encoder must also predict the next latent state of the other aircraft under its
> own action. This is the factual world model from the paper, built into the policy. The aim is that the policy
> "knows" what its action does to the traffic picture, which is what a shared avoidance convention needs.

Paper: Balestriero, LeCun, Varaku, "Counterfactual World Models: JEPAs That Reason About 'What If'", arXiv 2611.24778.
**The hail-mary session did not read the paper.** The method text in the parent document (section 0, MA item 5) is the
only source used here. Read the paper before you design the loss.

Terms used in this document:
- **Aux loss**: a second loss term that trains the encoder next to the PPO loss.
- **Token output**: the output vector of one input token after the Transformer blocks (`encoder.token_outputs`).
- **Slow copy**: a copy of the encoder whose weights are a moving average of the encoder weights; it gets no gradient.
- **Tier A**: evaluation without the shield. **Tier C**: evaluation with the full shield.

## 1. Time and rules

- Rules: `~/.claude/CLAUDE.md` and parent document section 2. Tune on seeds 13 / 17, choose on 7 / 11, never use 42.
- A training job needs the user's OK, unless the user sets away mode. Smoke run first. MA training needs a GPU.
- Measured: MA fine-tune `ma_route_ft`, 2M steps, 2 chained GPU jobs, about 7 h. GPU jobs waited more than 5 h in the
  queue on 2026-11-24. Pin `--gres=gpu:nvidia_rtx_pro_6000:1` if possible (A40: update 3 times slower).
- The parent document says: last training run for the competition starts by Wed 2026-11-25. So this topic has time
  for about 2 runs before the deadline. **Default: the submitted model does not change.** A new model replaces
  `sa_route_ft_final.pt` only if it passes section 7 on seeds 7 / 11.
- Do not edit `bluesky_ma`, `bluesky_fbt4`, `bluesky_rtft`. Make a new worktree (for example `bluesky_jepa`), copied
  from `bluesky_ma`. `scripts/train.py`, `rl_tf/networks.py`, `rl_tf/jepa.py`, `rl_tf/lidar.py` are identical in
  `bluesky_rtft` and `bluesky_ma`; `rl_tf/envs.py` of `bluesky_ma` is newer (final shield).

## 2. What we know (measured)

| Fact | Source |
|---|---|
| Final MA set (Tier C): clean 98.85 / 98.93 on 7 / 11, 99.04 on seed 42; 18 of 10 000 flights have an intrusion | parent status log, 2026-11-25 |
| The remaining intrusions are head-on meetings in passages 10 to 15 km wide. Prediction error is not the cause | diagnosis, status log 23:50 |
| True counterfactual branches: another heading command of aircraft i moves the other aircraft by only 0.11 km at 30 s | WM gate, status log 00:20 |
| A factual predictor (MLP, input features) has 41 to 49 % less position error than the straight line at 10 to 30 s | same |
| The commanded-heading track predicts worse than the straight line (commands change at each decision) | same |
| A 120 s learned predictor in the shield gave no gain (clean -0.18 / +0.08) | status log, `--mask-wm` |
| MA Lagrangian fine-tune `ma_route_ft_best` (2M steps from `sa_route_ft_final`): Tier A validation 95.9 %; Tier C -0.47 / -0.10, intrusions up; SA -0.33 / -1.00. Rejected | status log 02:45 |
| Longer SA fine-tune `sa_route_ft2` and dense-traffic fine-tune: worse than `sa_route_ft_final` | parent section 6 |
| Shield or mask inside training: the policy relies on the mask (Tier A -2 to -3) | parent section 6 |
| JEPA code exists since 2026-11-13: `rl_tf/jepa.py` (`TemporalJepa`: global features z, action-conditioned, slow copy, VICReg terms; masked-token loss). It was used for pretraining only, on scripted flights | `README.md` line 107 |
| That pretraining made the linear probes worse for intrusion (AUC 0.87 start weights -> 0.79 JEPA) and better for area and goal distance | `results/jepa_nolid_both_summary.json` |

## 3. Honest assessment before you start

1. **Small room in Tier C.** With the shield, intrusions are at 0.2 % of the flights and they are geometric (narrow
   passages). A better representation cannot open a passage. Expect the Tier C clean number to stay equal.
   The place where a learned convention can show is **Tier A** (best pure-RL MA values: 90.9 / 91.5 for lag2,
   validation 95.9 % for `ma_route_ft_best` on 200 flights).
2. **The reaction signal is small at short range.** One decision is 10 s. Within 30 s the other aircraft hardly
   react to the own command. In the own frame, the own action still changes the picture a lot (the frame turns and
   moves). So a 1-step loss teaches mostly own-motion geometry. The aircraft rows already carry velocity and CPA
   (closest point of approach), so this adds little. The interaction part needs a longer horizon (60 to 120 s).
   Its size is not measured yet. Measure it first (step 1 below).
3. **A convention is not a prediction task.** All aircraft share one policy. A convention appears when the reward
   makes an asymmetric rule pay. The aux loss can make that easier to learn; it does not create the incentive.
   The right-hand rule in the shield had no clear effect.
4. **Fine-tunes of `sa_route_ft_final` got worse three times.** A run with the aux loss needs a baseline run with the
   same recipe and no aux loss. Without it you cannot separate the aux loss from the fine-tune.
5. **One training seed per arm.** Run-to-run differences are about as large as the effects found so far. A claim
   needs 2 seeds per arm or a large effect.

## 4. Design

Encoder: `LidarTransformerEncoder` (`rl_tf/networks.py`). Model settings of `sa_route_ft_final`: 10 aircraft tokens
with CPA, 5 area tokens, 4 action tokens, 8 edge tokens, read-out token, d_model 128, 3 layers, features 256, 4 frames.
Token order: read-out, own state, lidar patches (30), aircraft (10), areas, goal, route, actions, edges.

**Loss L (latent, the user's idea).** For aircraft row j of aircraft i at decision t:
- context: token outputs h_t of the encoder (one pass; `forward` and `token_outputs` use the same blocks, so return
  both from one pass);
- predictor g: inputs = h_t[row j], h_t[read-out], embedding of the executed action a_t (2 values);
  output = h_t[row j] + g(...), last layer at zero (start = "no change", as `TemporalJepa.step`);
- target: token output of the slow copy for o_{t+1}, at the row that holds the **same aircraft** at t+1;
- loss: squared error over real rows; slow-copy rate from `ema_tau` (0.996 -> 1); add the VICReg variance term of
  `vicreg_terms` on the aircraft token outputs if the spread falls.
- horizon H: roll the predictor forward with a_t .. a_{t+H-1} (as `TemporalJepa.loss`). Start with H = 1 for the
  smoke run; choose the real H from step 1.

**Loss F (feature target, control arm).** Same predictor, but the target is the input row of that aircraft at t+1
(x, y, vx, vy, distance, closing speed, CPA time, CPA distance). No slow copy, no collapse. This is a plain
world-model loss, not a JEPA. If F gives the same result as L, the latent target adds nothing.

**Loss G (global, cheapest).** `TemporalJepa.loss` as it is: the 256 features of the whole observation. It needs no
row matching. Use it only as a fast first check of the training plumbing.

**Row matching (needed for L and F).** Aircraft rows are sorted by distance, so row j at t and row j at t+1 can be
different aircraft. `scripts/collect_jepa.py` (function `nb_ids`, line 103) shows how to get the aircraft index per
row. `VecEnv.step` must return these ids with each observation (new array `[E, N, K]`, -1 = empty). Rows with no
match at t+1 (aircraft gone, out of range) are out of the loss.

**Where in `scripts/train.py`.** The rollout buffers are `B_state [T, E, N, S]`, `B_lidar`, `B_raw` (executed action),
`B_done`. The next observation of step t is row t+1; keep the observation after the last step as row T.
A pair (t, t+1) is valid if `B_done[t]` is false and the aircraft exists at t+1 (an aircraft at its goal gets a
zero observation). Check how `VecEnv` resets a finished episode inside a rollout before you trust row t+1.
The update loop (line 493) already runs the encoder for all N aircraft of each sampled row. Add: one no-gradient
pass of the slow copy on the t+1 rows, the predictor, and `loss = ppo_loss + aux_coef * aux_loss`.

**Constraints.**
- `--aux-jepa-coef 0` (default) must give training that is bit-identical to the code before. Check with one seed.
- The policy file does not change (same `Policy` class, 790 853 weights). Predictor and slow copy go into the
  checkpoint `extra`, for resume only. Evaluation code and the submission stay as they are.
- One gradient clip covers all weights (`--max-grad-norm 0.5`). In the smoke run, log the gradient norm of the PPO
  loss and of the aux loss separately. Set the coefficient so that the aux norm is about 10 to 30 % of the PPO norm.
- Test resume across a chain job with the predictor and the slow copy (CLAUDE.md: check resume before a long run).
- No shield in training.

## 5. Steps and gates

1. **Measure the reaction (CPU, eval only, about 1 h).** `claude_tools/hm_wm_collect.py` flies true counterfactual
   branches (`inner._fixed_scenario`). It logs 3 decisions after the forced command (`max_steps=t + 3`, and
   `pos=br[t:t + 4]`). Copy the tool, log 12 decisions, run it **without the shield** (the training condition) and with
   it. Report the mean movement of the other aircraft at 60 / 90 / 120 s, for all pairs and for pairs within 30 km.
   **Gate:** if the movement at 120 s is below about 0.5 km (10 % of the 5 NM separation), the interaction signal is
   too weak for arm L to differ from own-motion geometry. Then tell the user and propose arm F only, or stop.
2. **Implement** loss G, then row ids, then L and F, each behind flags with default off. Unit test: predictor at
   zero gives loss = distance between h_t and the target; row matching on a hand-made case. Bit-identical check.
3. **Smoke run** (GPU, short): MA recipe below plus the aux flags, about 50k steps, 1 save point, 1 resume.
   Look for: non-finite values, spread of the token outputs (< 0.05 = collapse), gradient norms, seconds per step.
4. **Long runs** (user OK or away mode): see section 6. Calculate the finish time from the smoke run.
5. **Evaluate** as in section 7. Append dated status lines to the parent status log.

## 6. Arms

MA recipe (worked, file `claude_tools/marft_common.inc`, submit pattern `claude_tools/marft_submit.sh`): MA, 10 aircraft,
start `sa_route_ft_final.pt`, Lagrangian targets area 0.02 / intrusion 0.005, lr 1e-4 -> 1e-5, route 5 km with
`--mask-route-obs 2 --mask-route-progress 1`, 2M steps, 24 workers, 1 GPU.

| Arm | Aux loss | Status |
|---|---|---|
| 0 | none | exists: `ma_route_ft_best.pt` (worktree `bluesky_rtft`, `models/`); use it if seed, steps and recipe stay equal |
| L | latent target, row-matched, horizon from step 1 | new run |
| F | feature target, same predictor | new run, only if a GPU is free |

SA note: in SA the other aircraft are scripted and never react. An SA run tests the representation only, not a
convention. The single model must still fly SA, so every MA-trained arm needs the SA check in section 7.

## 7. Evaluation and success criteria (fix these before the runs)

Tools: `claude_tools/hm_snap.sh NAME` (frozen code copy), `hm_eval.sh` with a task file
(`MODEL ENV SEED EPISODES TAG FLAGS`), `hm_sum.py REF TAG... --seeds 13 17 --eps 600` (paired table, 95 % CI).
Final MA flags (Tier C): see the last status lines of the parent document (snapshot `tpioger/hm/snap/g15`).
Seeds 13 / 17 with 600 episodes, then 7 / 11 with 1000 episodes. Give the placement line after each table.

- **Primary (Tier A, MA, no shield):** intrusions per flight of arm L against arm 0, paired; success = the 95 % CI
  of the difference is below 0 on both 7 and 11, with clean not lower.
- **Guard 1 (Tier C, MA, final set):** clean against `sa_route_ft_final`; the model can replace it only if the
  difference is above 0 with its CI on 7 / 11. Equal is not enough (one model less to explain is better).
- **Guard 2 (SA, full shield):** clean not lower than `sa_route_ft_final` on 7 / 11.
- **Mechanism check (independent of the score):** on the true counterfactual branches of step 1, compare the
  predicted latent change g(h, a') - g(h, a) with the real change of the slow-copy token output. Report the
  correlation and the error against "no change". Also run the linear probes of `rl_tf/jepa.py` (`ridge_fit`, `auc`,
  `future_labels`: intrusion within 60 s) on the encoder of arm 0 and arm L.
- **Stop rule:** collapse in the smoke run that the variance term does not fix; or Tier A validation of arm L at
  0.5M steps more than 2 points below arm 0 at the same step.

## 8. Files

| What | Where |
|---|---|
| Existing JEPA loss, slow copy, probes | `rl_tf/jepa.py`; pretraining script `scripts/pretrain_jepa.py` |
| Encoder, token order, `token_outputs` | `rl_tf/networks.py` |
| PPO loop and buffers | `scripts/train.py` lines 395 to 525 |
| Row ids per aircraft token | `scripts/collect_jepa.py` line 103; `rl_tf/lidar.py` `aircraft_tokens` (line 224) |
| True counterfactual branches | `claude_tools/hm_wm_collect.py`; data of the gate: `tpioger/hm/wm/` |
| Input-feature predictor of the gate | `rl_tf/wm_pred.py` (in `bluesky_ma`), `claude_tools/hm_wm_train2.py` |
| Token world model on a frozen encoder (2026-11-13, never run) | `rl_tf/world_model.py`, `scripts/train_world_model.py` |
| MA recipe and submit scripts | `claude_tools/marft_common.inc`, `marft_smoke.sh`, `marft_submit.sh`, `slurm/chain.sh` |
| Best model | `/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt` |

## 9. Start prompt for the new session

```
Read /tudelft.net/staff-umbrella/rlml/tpioger/JEPA_AUX_HANDOFF.md fully before you act, then section 2 and the last
20 status lines of HAILMARY_HANDOFF.md. Topic: JEPA auxiliary loss in MA policy training (section 0).
Work in a new worktree `bluesky_jepa`, copied from `bluesky_ma`. Do not edit the other worktrees.
Do step 1 (reaction measurement, eval only) first and report its gate before you write training code.
Rules: ~/.claude/CLAUDE.md; ASD-STE100; seeds 13 / 17 to tune, 7 / 11 to choose, never 42; a training job needs my OK
after a clean smoke run; no new dependencies; no commit or push unless I ask; do not submit to the leaderboard.
After each result: paired table with 95 % CI, placement line, and a dated status line in HAILMARY_HANDOFF.md.
```
