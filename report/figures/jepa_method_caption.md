# Caption: `jepa_method.png` / `.pdf`

**Figure: Shield-Aware Predictive Training (SAPT; code name of the arm: `shtfcf`). Multi-agent, 1 M training steps from `sa_route_ft_final`.**

The observation $o_t$ has 60 tokens:
1. read-out token;
2. own state;
3. 30 lidar patches;
4. 10 aircraft;
5. 5 restricted areas;
6. goal (the route point replaces the goal when a route is active);
7. the 4 last actions;
8. 8 sector-edge tokens.

Hatched slots are empty and masked. Own state and lidar are stacked over 4 decisions.

One Transformer encoder (3 layers, width 128, 4 heads) gives the token outputs $h_t$:
- The actor reads the read-out token and gives the action $a_t$ (heading offset from the route-point bearing, speed).
- The value critic and the two cost critics (Lagrangian constraints: area events 0.02, intrusion events 0.005 per flight) are used in training only.

Dashed cyan parts are the prediction heads. They are used in training only. Each head reads token outputs of $h_t$ and the executed action $a_t$:
- The **feature head** predicts, for each other aircraft $j$, the change of its 8 observation values $k$ = 1 and 3 decisions later.
- The **trap head** predicts the change of the free-heading share. This share is the part of 9 test headings that the shield leaves free.
- A **counterfactual term** compares the risk of $a_t$ with the mean risk of other policy actions. The intrusion risk goes into the cost advantage, with weight 1. The trap risk goes into the reward advantage, with weight 10.

The gradient of the head losses reaches the encoder at most at 0.2 times the PPO gradient norm (logged share: median 0.10 to 0.15). Thus the heads shape how the encoder reads the lidar and the aircraft tokens.

The **shadow shield** (grey) computes its correction of $a_t$ but does not act: $a_t$ flies unchanged. Its cost is the corrected angle / 90° per decision, plus 0.5 per fallback. It also gives the target of the trap head.

At test time, only the encoder and the actor fly. The real shield can be on or off.

Source: `report/tools/fig_jepa.py`; facts from the checkpoint arguments (`jepa_shtfcf.pt`) and `scripts/train.py` of snapshot `j6`.
