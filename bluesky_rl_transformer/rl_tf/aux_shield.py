"""Learned shield at test time (report row 7, 2026-11-25). No training here.

The feature predictor of rl_tf/aux_wm.py (trained with --aux-feat-coef > 0 next to the policy) predicts, for each
aircraft row, the change of the row values k decisions later, given the action. This file uses it as a filter:

1. The policy gives its mean action a0 (heading, speed).
2. Predicted risk of an action a = max over the real rows of aux_wm.risk(predicted CPA time, predicted CPA distance),
   with predicted row = row of now + mu(h, a) * scale. For k > 1 the action is held for the k decisions.
3. If the predicted risk of a0 is above `threshold`, the filter tests a0 with heading offsets (action units, both
   signs) and takes the action with the lowest score = predicted risk + turn_cost * |offset|. It changes a0 only if
   the score gets better by more than `min_gain`. The speed action stays that of the policy.

Limits (state them in the report):
- Each aircraft chooses alone, at the same time as the others. The predictor saw the reactions of the other aircraft
  only as they were in training; it has no rule that two aircraft choose compatible sides.
- The predictor was trained on the actions of the policy (mean + noise). Large offsets are outside that range.
- The rule of the paper (c_cf = c_observed_next + mu(h, a') - mu(h, a)) needs the observed next step. At test time
  there is none before the action, so this filter uses the plain prediction mu(h, a).
"""
from __future__ import annotations
import numpy as np
import torch

from .aux_wm import AuxWM, ac_rows, ac_token_slice, risk
from .lidar import AC_FEATURES


def load_aux(model_path, policy, lidar, device="cpu", need="feat"):
    """The predictors saved in a policy file by scripts.train (keys aux_wm, aux_horizons)."""
    ck = torch.load(model_path, map_location=device, weights_only=False)
    if "aux_wm" not in ck:
        raise ValueError(f"{model_path}: no predictor weights (key aux_wm); train with --aux-feat-coef > 0")
    c, sd = ck["args"], ck["aux_wm"]
    has = lambda n: any(k.startswith(n + ".") for k in sd)
    if not has(need):
        raise ValueError(f"{model_path}: no '{need}' predictor in the file")
    aux = AuxWM(policy.encoder, ck["aux_horizons"], feat=has("feat"), latent=has("lat"),
                hidden=c.get("aux_hidden", 256), reach_km=c["max_range_km"] + lidar.ac_radius,
                margin_nm=c.get("aux_cf_margin_nm", 7.5), horizon_s=c.get("aux_cf_horizon_s", 120.0),
                trap=any(k.startswith("trap.") for k in sd), trap_ref=c.get("aux_trap_ref", 0.5),
                viol=sorted({int(x) for x in str(c.get("aux_viol_horizons", "1,3,6,12")).split(",")}) if has("viol") else (),
                prog=sorted({int(x) for x in str(c.get("aux_prog_horizons", "6,12")).split(",")}) if has("prog") else (),
                turn=sorted({int(x) for x in str(c.get("aux_turn_horizons", "1,3,6")).split(",")}) if has("turn") else ()).to(device)
    aux.load_state_dict(sd)
    return aux.eval()


class LearnedShieldFn:
    """policy_fn for rollout_episode (rl_tf/envs.py). Call reset() before each episode; stats() after it."""

    def __init__(self, policy, aux, device="cpu", horizon=1, offsets=(0.25, 0.5, 0.75, 1.0), threshold=0.0,
                 turn_cost=0.0, min_gain=0.01, margin_nm=None, horizon_s=None):
        if int(horizon) not in aux.horizons:
            raise ValueError(f"learned shield: horizon {horizon} is not in the trained horizons {aux.horizons}")
        self.policy, self.aux, self.device = policy, aux, device
        self.k, self.i = int(horizon), aux.horizons.index(int(horizon))
        offs = sorted({abs(float(o)) for o in offsets if float(o) != 0.0})
        self.offsets = [s * o for o in offs for s in (1.0, -1.0)]          # small offsets first: they win a tie
        self.threshold, self.turn_cost, self.min_gain = float(threshold), float(turn_cost), float(min_gain)
        self.margin_km = aux.margin_km if margin_nm is None else float(margin_nm) * 1.852
        self.horizon_s = aux.horizon_s if horizon_s is None else float(horizon_s)
        self.reset()

    def reset(self):
        self.n = self.over = self.changed = 0
        self.off_sum = self.risk0_sum = self.risk1_sum = 0.0

    def stats(self):
        return {"ls_decisions": self.n, "ls_over_threshold": self.over, "ls_changed": self.changed,
                "ls_mean_offset": self.off_sum / max(self.changed, 1), "ls_risk_policy": self.risk0_sum / max(self.n, 1),
                "ls_risk_chosen": self.risk1_sum / max(self.n, 1)}

    def predicted_risk(self, tok, state, action):
        """tok [B, N, T, d], state [B, N, S], action [B, N, A] -> predicted risk [B, N] at t + k."""
        enc, f = self.policy.encoder, self.aux.feat
        sl = ac_token_slice(enc)
        rows, real = ac_rows(enc, state)
        pred = rows + f(self.i, tok[..., sl, :], tok[..., 0, :], action.repeat(1, 1, self.k)) * f.scale[self.i]
        r = risk(pred[..., AC_FEATURES], pred[..., AC_FEATURES + 1].clamp_min(0.0), self.aux.reach_km,
                 self.margin_km, self.horizon_s)
        return (r * real).amax(dim=-1)

    @torch.no_grad()
    def __call__(self, raw_obs, built):
        ids = list(built)
        state = torch.as_tensor(np.stack([built[a][0] for a in ids])[None], device=self.device)
        lidar = torch.as_tensor(np.stack([built[a][1] for a in ids])[None], device=self.device)
        dist, _, _, tok = self.policy.forward_tokens(state, lidar)
        a0 = dist.mean.clamp(-1.0, 1.0)                                    # [1, N, A]
        r0 = self.predicted_risk(tok, state, a0)
        active = r0 > self.threshold
        best_a, best_s, best_r, best_o = a0.clone(), r0.clone(), r0.clone(), torch.zeros_like(r0)
        if bool(active.any()):
            for off in self.offsets:
                a = a0.clone()
                a[..., 0] = (a0[..., 0] + off).clamp(-1.0, 1.0)
                r = self.predicted_risk(tok, state, a)
                s = r + self.turn_cost * abs(off)
                take = active & (s < best_s - 1e-9) & (s < r0 - self.min_gain)
                best_a = torch.where(take.unsqueeze(-1), a, best_a)
                best_s, best_r = torch.where(take, s, best_s), torch.where(take, r, best_r)
                best_o = torch.where(take, torch.full_like(r0, abs(off)), best_o)
        ch = best_o > 0
        self.n += len(ids)
        self.over += int(active.sum().item())
        self.changed += int(ch.sum().item())
        self.off_sum += float(best_o.sum().item())
        self.risk0_sum += float(r0.sum().item())
        self.risk1_sum += float(best_r.sum().item())
        act = best_a[0].cpu().numpy().astype(np.float32)
        return {a: act[i] for i, a in enumerate(ids)}


class TrapPrioFn:
    """policy_fn for rollout_episode that also gives the shield the trap forecast of each aircraft (2026-11-25,
    --mask-trap-prio 1): predicted change of the free-heading share `horizon` decisions ahead under the action of
    the policy (trap predictor of rl_tf/aux_wm.py). The actions are those of base_fn, unchanged."""

    def __init__(self, policy, aux, env, base_fn, device="cpu", horizon=3):
        if aux.trap is None or int(horizon) not in aux.horizons:
            raise ValueError(f"trap priority: needs the trap predictor with horizon {horizon} (trained: {aux.horizons})")
        self.policy, self.aux, self.env, self.base, self.device = policy, aux, env, base_fn, device
        self.k, self.i = int(horizon), aux.horizons.index(int(horizon))

    @torch.no_grad()
    def __call__(self, raw_obs, built):
        acts = self.base(raw_obs, built)
        ids = list(built)
        state = torch.as_tensor(np.stack([built[a][0] for a in ids])[None], device=self.device)
        lidar = torch.as_tensor(np.stack([built[a][1] for a in ids])[None], device=self.device)
        tok = self.policy.forward_tokens(state, lidar)[3]
        act = torch.as_tensor(np.stack([acts[a] for a in ids])[None], device=self.device).repeat(1, 1, self.k)
        o = self.aux.own
        d = self.aux.trap(self.i, tok[..., o:o + 1, :], tok[..., 0, :], act)[0, :, 0, 0] * self.aux.TRAP_SCALE
        self.env.trap_score = {str(self.env._ac_id(a)): float(d[j]) for j, a in enumerate(ids)}
        return acts


class RiskTableFn:
    """JEPA as a tie-breaker inside the shield (2026-11-26, learned-rules study H3, arm d). policy_fn for
    rollout_episode. The actions are those of base_fn, unchanged. For each aircraft it gives the environment a table:
    predicted risk of n heading requests on the grid -1 .. +1 (action units = offset / goal_offset_deg from the
    reference bearing). Risk = sum over the kinds in use (loss of separation, area entry, sector exit) of the
    probability from the violation heads, mean over `horizons`; the logit is moved by -log(posw), the class weight of
    the training loss. The shield (FlightEnv._mask_turn, --mask-jepa-tie) reads env.jepa_risk: among the headings
    that the rules allow, it takes the one with the lowest risk if the request of the policy is worse by more than a
    threshold. `policy` and `aux` can come from another model file than the policy that flies (same observation)."""

    def __init__(self, policy, aux, env, base_fn, device="cpu", horizons=(6, 12), kinds=(1.0, 1.0, 1.0), n=19, posw=10.0,
                 prog=0.0):
        if aux.viol is None:
            raise ValueError("risk table: the model has no violation heads (train with --aux-viol-coef > 0)")
        if float(prog) > 0.0 and aux.prog is None:
            raise ValueError("risk table: the model has no no-progress head (train with --aux-prog-coef > 0)")
        self.prog = float(prog)                        # weight of the no-progress probability (mean of its horizons)
        self.policy, self.aux, self.env, self.base, self.device = policy, aux, env, base_fn, device
        hz = list(aux.viol.horizons)
        self.hi = [hz.index(int(k)) for k in horizons]
        self.kw = torch.tensor([float(x) for x in kinds], device=device)
        self.grid = torch.linspace(-1.0, 1.0, int(n), device=device)
        self.shift = float(np.log(max(float(posw), 1e-6)))

    @torch.no_grad()
    def __call__(self, raw_obs, built):
        acts = self.base(raw_obs, built)
        ids = list(built)
        state = torch.as_tensor(np.stack([built[a][0] for a in ids])[None], device=self.device)
        lidar = torch.as_tensor(np.stack([built[a][1] for a in ids])[None], device=self.device)
        tok = self.policy.forward_tokens(state, lidar)[3]
        h_own, h_cls = tok[..., self.aux.own, :], tok[..., 0, :]
        a0 = torch.as_tensor(np.stack([np.asarray(acts[a], dtype=np.float32) for a in ids])[None], device=self.device)
        R = []
        for c in self.grid:
            a = a0.clone()
            a[..., 0] = c
            pr = torch.stack([torch.sigmoid(self.aux.viol(i, h_own, h_cls, a) - self.shift) for i in self.hi])   # [H, 1, N, 3]
            r = (pr * self.kw).sum(-1).mean(0)[0]
            if self.prog > 0.0:
                n_p = len(self.aux.prog.horizons)
                r = r + self.prog * sum(torch.sigmoid(self.aux.prog(i, h_own, h_cls, a)[..., 0]) for i in range(n_p))[0] / n_p
            R.append(r)
        R = torch.stack(R).cpu().numpy()                                   # [n, N]
        self.env.jepa_risk = {str(self.env._ac_id(a)): R[:, j].astype(np.float64) for j, a in enumerate(ids)}
        return acts


class ViolShieldFn:
    """Search shield with the violation heads (2026-11-26, learned-rules study H3). policy_fn for rollout_episode.
    For each aircraft: candidates = the heading action of the policy and that action with offsets (action units, both
    signs). The violation heads (rl_tf/aux_wm.ViolHead) give, for each candidate, the probability of a loss of
    separation / area entry / sector exit within each horizon, if the aircraft takes the candidate now and then
    follows the policy. A candidate is blocked if the largest probability (over the horizons and kinds in use) is at
    least `threshold`. Choice: the policy action if it is not blocked; else the free candidate nearest to it; if all
    candidates are blocked, the candidate with the lowest largest probability. The speed action stays that of the
    policy. Hand-made rules can act after it in the environment (the backstop)."""

    def __init__(self, policy, aux, device="cpu", offsets=(0.125, 0.25, 0.375, 0.5, 0.75, 1.0), threshold=0.5,
                 horizons=None, kinds=(1.0, 1.0, 1.0)):
        if aux.viol is None:
            raise ValueError("search shield: the model has no violation heads (train with --aux-viol-coef > 0)")
        self.policy, self.aux, self.device = policy, aux, device
        offs = sorted({abs(float(o)) for o in offsets if float(o) != 0.0})
        self.offsets = [0.0] + [s_ * o for o in offs for s_ in (1.0, -1.0)]       # near offsets first
        self.threshold = float(threshold)
        hz = list(aux.viol.horizons)
        self.hi = [hz.index(int(k)) for k in (horizons or hz)]
        self.kw = torch.tensor([float(x) for x in kinds], device=device)          # 0 = this kind is not used
        self.reset()

    def reset(self):
        self.n = self.blocked = self.changed = self.all_blocked = 0
        self.off_sum = 0.0

    def stats(self):
        return {"vs_decisions": self.n, "vs_policy_blocked": self.blocked, "vs_changed": self.changed,
                "vs_all_blocked": self.all_blocked, "vs_mean_offset": self.off_sum / max(self.changed, 1)}

    @torch.no_grad()
    def __call__(self, raw_obs, built):
        ids = list(built)
        state = torch.as_tensor(np.stack([built[a][0] for a in ids])[None], device=self.device)
        lidar = torch.as_tensor(np.stack([built[a][1] for a in ids])[None], device=self.device)
        dist, _, _, tok = self.policy.forward_tokens(state, lidar)
        a0 = dist.mean.clamp(-1.0, 1.0)                                    # [1, N, A]
        cands, risks = [], []
        for off in self.offsets:
            a = a0.clone()
            a[..., 0] = (a0[..., 0] + off).clamp(-1.0, 1.0)
            pr = self.aux.viol_prob(tok, a)[self.hi]                       # [H, 1, N, 3]
            cands.append(a)
            risks.append((pr * self.kw).amax(dim=(0, 3))[0])               # [N]
        R = torch.stack(risks)                                             # [C, N]
        free = R < self.threshold
        first_free = free.float().argmax(dim=0)                            # first free candidate (near offsets first)
        best = torch.where(free.any(dim=0), first_free, R.argmin(dim=0))   # [N]
        A = torch.stack(cands)[:, 0]                                       # [C, N, A]
        out = A[best, torch.arange(len(ids))]
        ch = best != 0
        self.n += len(ids)
        self.blocked += int((~free[0]).sum().item())
        self.changed += int(ch.sum().item())
        self.all_blocked += int((~free.any(dim=0)).sum().item())
        self.off_sum += float(sum(abs(self.offsets[int(b)]) for b in best[ch]))
        act = out.cpu().numpy().astype(np.float32)
        return {a: act[i] for i, a in enumerate(ids)}
