"""World-model auxiliary loss inside PPO training (2026-11-25, tpioger/JEPA_AUX_HANDOFF.md). All flags default off.

Source of the counterfactual rule: Balestriero, LeCun, Varaku, "Counterfactual World Models: JEPAs That Reason About
'What If'", arXiv 2611.24778. The paper trains one factual predictor mu(h, a) with a squared loss on a frozen encoder
and answers "what if a'" with  c_cf = c_observed_next + mu(h, a') - mu(h, a)  (one short transition). The paper has no
policy loss; the use inside PPO below is our design.

Terms:
- row: one aircraft token of the observation (the K nearest other aircraft, nearest first). Rows are sorted by
  distance, so the same aircraft can change its row between two decisions. `nb` [.., K] holds the aircraft index of
  each row (-1 = empty); `match_rows` gives, for each row at t, the row of the same aircraft at t + k.
- token output: output of one token after the Transformer blocks and the last norm.
- feat target (arm F): the change of the 8 input values of the row (x, y, vx, vy, distance, closing speed, CPA time,
  CPA distance; CPA = closest point of approach) from t to t + k.
- latent target (arm L): the token output of a slow copy of the encoder (moving average, no gradient) at t + k.
- counterfactual risk (arm CF): risk of the next observation if the aircraft had chosen a' and the other aircraft
  had done what they did: the rule above on the CPA values, k = 1.
- trap target (arm T): the change of the free-heading share from t to t + k. Free-heading share = share of the test
  headings that the shield finds free at a decision (heading_mask.free_share_arc; 0 = trap, the shield has no free
  heading). The predictor reads the own-state token and the read-out token. Trap risk = max(0, 1 - share / ref).
  Counterfactual trap term: the rule above on the share, k = 1 ("would another action have kept more headings free").
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn

from .lidar import AC_FEATURES, CPA_NORM_S

NM2KM = 1.852


class RowPredictor(nn.Module):
    """One MLP per horizon k: (token output of the row, token output of the read-out, the k executed actions)
    -> predicted change of the target of that row. The last layer starts at zero: the start is "no change"."""

    def __init__(self, d_model, out_dim, horizons=(1,), action_dim=2, hidden=256, act_embed=32):
        super().__init__()
        self.horizons, self.out_dim, self.action_dim = tuple(int(k) for k in horizons), int(out_dim), int(action_dim)
        self.act = nn.ModuleList([nn.Linear(action_dim * k, act_embed) for k in self.horizons])
        self.net = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_model + act_embed, hidden), nn.GELU(),
                                                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
                                  for _ in self.horizons])
        for n in self.net:
            nn.init.zeros_(n[-1].weight)
            nn.init.zeros_(n[-1].bias)
        # scale of the target change per horizon and value (root mean square of the first batch, then fixed)
        self.register_buffer("scale", torch.ones(len(self.horizons), out_dim))
        self.register_buffer("scale_set", torch.zeros(len(self.horizons), dtype=torch.bool))

    def forward(self, i, h_row, h_cls, actions):
        """i: index of the horizon. h_row [..., K, d], h_cls [..., d], actions [..., k * A] -> change [..., K, out],
        in units of self.scale[i]."""
        ctx = torch.cat([h_cls, self.act[i](actions)], dim=-1)
        ctx = ctx.unsqueeze(-2).expand(*h_row.shape[:-1], ctx.shape[-1])
        return self.net[i](torch.cat([h_row, ctx], dim=-1))

    @torch.no_grad()
    def set_scale(self, i, delta, mask):
        """First batch of horizon i: scale = root mean square of the real change over the valid rows (floor 1e-3)."""
        if bool(self.scale_set[i]) or not bool(mask.any()):
            return
        self.scale[i] = delta[mask].pow(2).mean(dim=0).sqrt().clamp_min(1e-3)
        self.scale_set[i] = True


def match_rows(nb, k):
    """nb [T + 1, E, N, K] aircraft index per row (-1 = empty). Returns idx [T, E, N, K] int64: the row at t + k that
    holds the aircraft of row j at t; -1 if the row is empty, the aircraft is not in the rows at t + k, or t + k > T."""
    T1 = nb.shape[0]
    idx = np.full(nb[:-1].shape, -1, dtype=np.int64)
    if T1 - 1 - k < 0:
        return idx
    a, b = nb[:T1 - k], nb[k:]
    eq = (a[..., :, None] == b[..., None, :]) & (a[..., :, None] >= 0)
    j = eq.argmax(axis=-1)
    idx[:T1 - k] = np.where(eq.any(axis=-1), j, -1)[:T1 - 1]
    return idx


def pair_valid(alive, done, k):
    """alive [T + 1, E, N], done [T, E, N] (the environment ended at step t). Returns [T, E, N] bool: the aircraft
    flies at t and at t + k, and no environment end lies in the steps t .. t + k - 1."""
    T = done.shape[0]
    ok = np.zeros(done.shape, dtype=bool)
    if T - k + 1 <= 0:
        return ok
    v = alive[:T - k + 1] & alive[k:T + 1]
    for j in range(k):
        v &= ~done[j:T - k + 1 + j]
    ok[:T - k + 1] = v
    return ok


def ac_rows(enc, state):
    """Aircraft rows of a state [..., S] -> values [..., K, ac_f] and the real-row mask [..., K] (see encoder.embed)."""
    o = state.shape[-1] - enc.extra
    n = enc.k * enc.ac_f
    rows = state[..., o:o + n].reshape(*state.shape[:-1], enc.k, enc.ac_f)
    return rows, state[..., o + n:o + n + enc.k] >= 0.5


def ac_token_slice(enc):
    """Places of the aircraft tokens in the token list (read-out, own state, lidar patches, aircraft, ...)."""
    s = enc.cls + 1 + enc.n_tok
    return slice(s, s + enc.k)


def risk(t_cpa, d_cpa, reach_km, margin_km, horizon_s):
    """Conflict measure of one row in [0, 1] from the row values (CPA time / CPA_NORM_S, CPA distance / reach):
    max(0, 1 - d_cpa / margin) * max(0, 1 - t_cpa / horizon). An aircraft that goes away has t_cpa = 0 and
    d_cpa = distance of now, so the same formula covers a loss of separation of now."""
    return (torch.relu(1.0 - d_cpa * (reach_km / margin_km)) *
            torch.relu(1.0 - t_cpa.clamp_min(0.0) * (CPA_NORM_S / horizon_s)))


def gather_rows(x, idx):
    """x [..., K, F], idx [..., K] (row at the later decision, -1 = none) -> x of the matched row [..., K, F]."""
    return torch.gather(x, -2, idx.clamp_min(0).unsqueeze(-1).expand(*idx.shape, x.shape[-1]))


VIOL_KINDS = ("intrusion_events", "restricted_area_events", "sector_exit_events")


class ViolHead(nn.Module):
    """Violation heads (2026-11-26, learned-rules study H2): one MLP per horizon k. Input: own-state token output,
    read-out token output and the action of this decision. Output: 3 logits = the aircraft gets a new loss of
    separation / area entry / sector exit within the next k decisions, if it takes this action now and then follows
    the policy. A learned "what happens if" for each candidate heading (used by the search shield, aux_shield.py)."""

    def __init__(self, d_model, horizons=(1, 3, 6, 12), action_dim=2, hidden=256, act_embed=32, out=len(VIOL_KINDS)):
        super().__init__()
        self.horizons = tuple(int(k) for k in horizons)
        self.act = nn.ModuleList([nn.Linear(action_dim, act_embed) for _ in self.horizons])
        self.net = nn.ModuleList([nn.Sequential(nn.Linear(2 * d_model + act_embed, hidden), nn.GELU(),
                                                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, int(out)))
                                  for _ in self.horizons])

    def forward(self, i, h_own, h_cls, action):
        """h_own, h_cls [..., d], action [..., A] -> logits [..., 3] of horizon index i."""
        return self.net[i](torch.cat([h_own, h_cls, self.act[i](action)], dim=-1))


def viol_targets(ev, alive, done, k):
    """ev [T, E, N, 3] new events at each step (0 for an aircraft that does not fly), alive [T + 1, E, N], done [T, E, N]
    (the environment ended at step t). Returns (target [T, E, N, 3] in {0, 1}: an event in the steps t .. t + k - 1 of
    the same flight; valid [T, E, N]: the aircraft flies at t and the window lies in the rollout)."""
    T = ev.shape[0]
    tgt = np.zeros(ev.shape, dtype=np.float32)
    same = np.ones(done.shape, dtype=bool)                 # no environment end in the steps t .. t + i - 1
    for i in range(k):
        if i >= T:
            break
        tgt[:T - i] = np.maximum(tgt[:T - i], (ev[i:] > 0) * same[:T - i, ..., None])
        same[:T - i - 1] &= ~done[i:T - 1] if i < T - 1 else True
    valid = alive[:T].copy()
    valid[max(T - k + 1, 0):] = False
    return tgt, valid


TURN_SCALE_DEG = 10.0                                  # unit of the heading change of another aircraft


def turn_targets(trk, nb, alive, done, k):
    """Turn head (2026-11-26, arm SA-H2s, failure class "the other aircraft turns"). trk [T + 1, E, N, K]: track angle
    (degrees) of the aircraft in each row at each decision (the direction of its observed velocity; < -900 = empty
    row); nb [T + 1, E, N, K] aircraft index per row; alive [T + 1, E, N]; done [T, E, N].
    Returns (target [T, E, N, K] = track change from t to t + k in units of TURN_SCALE_DEG, wrapped to +-180 deg;
    valid [T, E, N, K]: the same aircraft is in the rows at t and t + k, same flight, both angles known)."""
    T = trk.shape[0] - 1
    idx = match_rows(nb, k)                                                     # [T, E, N, K]
    nxt = np.concatenate([trk[k:], np.full((min(k, T + 1),) + trk.shape[1:], -1000.0, np.float32)], axis=0)[:T]
    t_next = np.take_along_axis(nxt, np.clip(idx, 0, None), axis=-1)
    valid = (idx >= 0) & pair_valid(alive, done, k)[..., None] & (trk[:T] > -900.0) & (t_next > -900.0)
    d = (t_next - trk[:T] + 180.0) % 360.0 - 180.0
    return (d / TURN_SCALE_DEG * valid).astype(np.float32), valid


def prog_targets(gd, alive, done, k, min_km):
    """Progress head (2026-11-26, arm H2s). gd [T, E, N]: progress measure (km) at the decision of step t (remaining
    route length while the route is on, else the goal distance; < 0 = not known). alive [T + 1, E, N], done [T, E, N].
    Returns (target [T, E, N] in {0, 1}: 1 = NO progress, the measure fell by less than min_km x k from t to t + k;
    valid [T, E, N]: the aircraft flies at t and t + k in the same flight, t + k lies in the rollout, both values
    are known)."""
    T = gd.shape[0]
    nxt = np.concatenate([gd[k:], np.full((min(k, T),) + gd.shape[1:], -1.0, np.float32)], axis=0)[:T]
    valid = pair_valid(alive, done, k) & (gd >= 0.0) & (nxt >= 0.0)
    tgt = ((gd - nxt) < float(min_km) * k).astype(np.float32) * valid
    return tgt, valid


class AuxWM(nn.Module):
    """Predictors (and the slow encoder copy for the latent target) next to a Policy. Not part of the policy file."""

    TRAP_SCALE = 0.1                                   # unit of the free-share change (about one of 9 headings)

    def __init__(self, encoder, horizons=(1,), feat=True, latent=False, hidden=256, reach_km=59.26,
                 margin_nm=7.5, horizon_s=120.0, trap=False, trap_ref=0.5, viol=(), prog=(), turn=()):
        super().__init__()
        if not (encoder.k and encoder.cls and encoder.ac_f > AC_FEATURES):
            raise ValueError("the world-model loss needs --ac-tokens > 0, --ac-cpa 1 and --cls-token 1")
        d = encoder.d_model
        self.horizons = tuple(sorted(int(k) for k in horizons))
        self.feat = RowPredictor(d, encoder.ac_f, self.horizons, hidden=hidden) if feat else None
        self.lat = RowPredictor(d, d, self.horizons, hidden=hidden) if latent else None
        self.trap, self.trap_ref, self.own = None, float(trap_ref), int(encoder.cls)   # own-state token
        if trap:
            self.trap = RowPredictor(d, 1, self.horizons, hidden=hidden)
            self.trap.scale.fill_(self.TRAP_SCALE)     # fixed scale: most decisions have no change
            self.trap.scale_set.fill_(True)
        self.viol = ViolHead(d, viol, hidden=hidden) if len(viol) else None
        self.prog = ViolHead(d, prog, hidden=hidden, out=1) if len(prog) else None   # no-progress head (arm H2s)
        self.turn = None                               # turn head (arm SA-H2s): heading change of each other aircraft
        if len(turn):
            self.turn = RowPredictor(d, 1, turn, hidden=hidden)
            self.turn.scale_set.fill_(True)            # fixed scale 1: the targets are in units of TURN_SCALE_DEG
        self.slow = None
        if latent:
            self.slow = copy.deepcopy(encoder)
            for p in self.slow.parameters():
                p.requires_grad_(False)
        self.reach_km, self.margin_km, self.horizon_s = float(reach_km), float(margin_nm) * NM2KM, float(horizon_s)

    def predictor_parameters(self):
        return [p for m in (self.feat, self.lat, self.trap, self.viol, self.prog, self.turn) if m is not None for p in m.parameters()]

    @torch.no_grad()
    def update_slow(self, encoder, tau):
        if self.slow is None:
            return
        for po, pt in zip(encoder.parameters(), self.slow.parameters()):
            pt.mul_(tau).add_(po.detach(), alpha=1.0 - tau)
        for bo, bt in zip(encoder.buffers(), self.slow.buffers()):
            bt.copy_(bo)

    def losses(self, enc, tok, state, nxt, feat_grad=1.0, lat_grad=1.0):
        """Prediction losses of one minibatch.
        tok [B, N, Ttok, d]: token outputs of the policy encoder at t (with gradient). state [B, N, S] at t.
        nxt: one dict per horizon: state [B, N, S] at t + k, lidar [B, N, C, R] at t + k (latent target only),
        idx [B, N, K] matched rows (-1 = none), valid [B, N], actions [B, N, k * A] (executed, clipped).
        feat_grad, lat_grad: share of the gradient of each loss that goes into the encoder (0 = the predictor learns
        on a fixed encoder output). The predictors always get the full gradient; the loss values do not change.
        Both losses are in units of the "no change" error scale (set on the first batch).
        Returns (feature loss or None, latent loss or None, dict of float diagnostics)."""
        sl = ac_token_slice(enc)
        h_row, h_cls = tok[..., sl, :], tok[..., 0, :]
        rows, real = ac_rows(enc, state)
        l_feat = l_lat = None
        part = lambda x, g: x if g == 1.0 else x.detach() + g * (x - x.detach())
        info = {"spread": float(h_row.detach()[real].std(dim=0).mean().item()) if bool(real.any()) else 0.0}
        for i, (k, n) in enumerate(zip(self.horizons, nxt)):
            mask = real & (n["idx"] >= 0) & n["valid"].unsqueeze(-1)            # [B, N, K]
            cnt = mask.sum().clamp_min(1)
            info[f"pairs_k{k}"] = int(mask.sum().item())
            if self.feat is not None:
                rows_n, _ = ac_rows(enc, n["state"])
                delta = gather_rows(rows_n, n["idx"]) - rows
                self.feat.set_scale(i, delta, mask)
                sc = self.feat.scale[i].clone()        # copy: set_scale of the next horizon writes the buffer
                err = (self.feat(i, part(h_row, feat_grad), part(h_cls, feat_grad), n["actions"])
                       - delta / sc).pow(2).mean(dim=-1)
                e = (err * mask).sum() / cnt
                base = ((delta / sc).pow(2).mean(dim=-1) * mask).sum() / cnt
                info[f"feat_k{k}"], info[f"feat_base_k{k}"] = float(e.item()), float(base.item())
                l_feat = e if l_feat is None else l_feat + e
            if self.lat is not None:
                with torch.no_grad():
                    b_, n_ = n["state"].shape[:2]
                    tgt, _ = self.slow.token_outputs(n["state"].reshape(b_ * n_, -1),
                                                     n["lidar"].reshape(b_ * n_, *n["lidar"].shape[2:]))
                    tgt = gather_rows(tgt.reshape(b_, n_, *tgt.shape[1:])[..., sl, :], n["idx"])
                    self.lat.set_scale(i, tgt - h_row.detach(), mask)
                hr, sc = part(h_row, lat_grad), self.lat.scale[i].clone()
                err = ((hr - tgt) / sc + self.lat(i, hr, part(h_cls, lat_grad), n["actions"])).pow(2).mean(dim=-1)
                e = (err * mask).sum() / cnt
                base = (((h_row.detach() - tgt) / sc).pow(2).mean(dim=-1) * mask).sum() / cnt
                info[f"lat_k{k}"], info[f"lat_base_k{k}"] = float(e.item()), float(base.item())
                l_lat = e if l_lat is None else l_lat + e
        n_h = len(self.horizons)
        return (None if l_feat is None else l_feat / n_h), (None if l_lat is None else l_lat / n_h), info

    @torch.no_grad()
    def cf_advantage(self, enc, tok, state, state_next, idx, valid, action, alt):
        """Counterfactual risk advantage of the executed action (k = 1), per aircraft.
        tok [B, N, Ttok, d], state and state_next [B, N, S], idx [B, N, K], valid [B, N], action [B, N, A] (executed,
        clipped), alt [M, B, N, A] (other actions of the policy, clipped).
        Returns (A [B, N] = risk observed at t + 1 minus the mean risk under the other actions; 0 where not valid,
        observed risk [B, N])."""
        if self.feat is None or self.horizons[0] != 1:
            raise ValueError("the counterfactual term needs the feature predictor with horizon 1")
        sl = ac_token_slice(enc)
        h_row, h_cls = tok[..., sl, :], tok[..., 0, :]
        _, real = ac_rows(enc, state)
        rows_n, _ = ac_rows(enc, state_next)
        obs = gather_rows(rows_n, idx)                                           # observed rows at t + 1
        mask = real & (idx >= 0) & valid.unsqueeze(-1)
        t_i, d_i = AC_FEATURES, AC_FEATURES + 1
        sc = self.feat.scale[0]
        r = lambda t, d: (risk(t, d.clamp_min(0.0), self.reach_km, self.margin_km, self.horizon_s) * mask).amax(dim=-1)
        r_obs = r(obs[..., t_i], obs[..., d_i])
        mu = self.feat(0, h_row, h_cls, action) * sc                             # [B, N, K, F]
        r_alt = torch.zeros_like(r_obs)
        for a in alt:
            cf = obs + self.feat(0, h_row, h_cls, a) * sc - mu
            r_alt += r(cf[..., t_i], cf[..., d_i])
        return (r_obs - r_alt / len(alt)) * valid, r_obs

    def trap_loss(self, tok, free, nxt, grad=1.0):
        """Prediction loss of the free-heading share. tok [B, N, Ttok, d] (with gradient); free [B, N] at t;
        nxt: one dict per horizon: free [B, N] at t + k, valid [B, N] (both shares known, same flight),
        actions [B, N, k * A]. grad: share of the gradient that goes into the encoder.
        Returns (loss in units of TRAP_SCALE^2, dict of float diagnostics)."""
        part = lambda x, g: x if g == 1.0 else x.detach() + g * (x - x.detach())
        h_own, h_cls = part(tok[..., self.own:self.own + 1, :], grad), part(tok[..., 0, :], grad)
        loss, info = None, {}
        for i, (k, n) in enumerate(zip(self.horizons, nxt)):
            mask = n["valid"]
            cnt = mask.sum().clamp_min(1)
            tgt = (n["free"] - free) / self.TRAP_SCALE
            err = (self.trap(i, h_own, h_cls, n["actions"])[..., 0, 0] - tgt).pow(2)
            e = (err * mask).sum() / cnt
            info[f"trap_k{k}"] = float(e.item())
            info[f"trap_base_k{k}"] = float(((tgt.pow(2) * mask).sum() / cnt).item())
            info[f"trap_pairs_k{k}"] = int(mask.sum().item())
            loss = e if loss is None else loss + e
        return loss / len(self.horizons), info

    def trap_risk(self, free):
        return torch.relu(1.0 - free.clamp(0.0, 1.0) / self.trap_ref)

    @torch.no_grad()
    def cf_trap(self, tok, free_next, valid, action, alt):
        """Counterfactual trap advantage of the executed action (k = 1), per aircraft.
        tok [B, N, Ttok, d], free_next [B, N] (share observed at t + 1), valid [B, N], action [B, N, A],
        alt [M, B, N, A]. Returns (A [B, N] = trap risk observed at t + 1 minus the mean trap risk under the other
        actions, 0 where not valid; observed trap risk [B, N], 0 where not valid)."""
        if self.trap is None or self.horizons[0] != 1:
            raise ValueError("the counterfactual trap term needs the trap predictor with horizon 1")
        h_own, h_cls = tok[..., self.own:self.own + 1, :], tok[..., 0, :]
        mu = self.trap(0, h_own, h_cls, action)[..., 0, 0]
        r_obs = self.trap_risk(free_next)
        r_alt = torch.zeros_like(r_obs)
        for a in alt:
            r_alt += self.trap_risk(free_next + (self.trap(0, h_own, h_cls, a)[..., 0, 0] - mu) * self.TRAP_SCALE)
        return (r_obs - r_alt / len(alt)) * valid, r_obs * valid

    def viol_loss(self, tok, action, tgts, grad=1.0, pos_weight=10.0):
        """Loss of the violation heads. tok [B, N, Ttok, d] (with gradient), action [B, N, A] (executed, clipped),
        tgts: one (target [B, N, 3], valid [B, N]) per horizon. Binary cross-entropy; a positive example counts
        pos_weight times (events are rare). Returns (loss, dict of float diagnostics)."""
        part = lambda x, g: x if g == 1.0 else x.detach() + g * (x - x.detach())
        h_own, h_cls = part(tok[..., self.own, :], grad), part(tok[..., 0, :], grad)
        pw = torch.full((len(VIOL_KINDS),), float(pos_weight), device=tok.device)
        loss, info = None, {}
        for i, (k, (tgt, valid)) in enumerate(zip(self.viol.horizons, tgts)):
            logit = self.viol(i, h_own, h_cls, action)
            bce = nn.functional.binary_cross_entropy_with_logits(logit, tgt, pos_weight=pw, reduction="none").mean(-1)
            cnt = valid.sum().clamp_min(1)
            e = (bce * valid).sum() / cnt
            with torch.no_grad():
                pos = (tgt * valid.unsqueeze(-1)).sum(dim=(0, 1))
                pr = torch.sigmoid(logit)
                info[f"viol_k{k}"] = float(e.item())
                info[f"viol_pos_k{k}"] = float(pos.sum().item() / cnt.item())
                hit = (pr * tgt * valid.unsqueeze(-1)).sum() / pos.sum().clamp_min(1)
                bg = (pr * (1 - tgt) * valid.unsqueeze(-1)).sum() / ((1 - tgt) * valid.unsqueeze(-1)).sum().clamp_min(1)
                info[f"viol_p_pos_k{k}"], info[f"viol_p_neg_k{k}"] = float(hit.item()), float(bg.item())
            loss = e if loss is None else loss + e
        return loss / len(self.viol.horizons), info

    @torch.no_grad()
    def viol_prob(self, tok, action):
        """Probabilities [H, B, N, 3] of a violation within each horizon for the given action [B, N, A]."""
        h_own, h_cls = tok[..., self.own, :], tok[..., 0, :]
        return torch.stack([torch.sigmoid(self.viol(i, h_own, h_cls, action)) for i in range(len(self.viol.horizons))])

    def prog_loss(self, tok, action, tgts, grad=1.0):
        """Loss of the no-progress head. tok [B, N, Ttok, d] (with gradient), action [B, N, A] (executed, clipped),
        tgts: one (target [B, N], valid [B, N]) per horizon (prog_targets). Binary cross-entropy, no class weight (the
        probabilities are used as they are in the what-if cost). Returns (loss, dict of float diagnostics)."""
        part = lambda x, g: x if g == 1.0 else x.detach() + g * (x - x.detach())
        h_own, h_cls = part(tok[..., self.own, :], grad), part(tok[..., 0, :], grad)
        loss, info = None, {}
        for i, (k, (tgt, valid)) in enumerate(zip(self.prog.horizons, tgts)):
            logit = self.prog(i, h_own, h_cls, action)[..., 0]
            bce = nn.functional.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
            cnt = valid.sum().clamp_min(1)
            e = (bce * valid).sum() / cnt
            with torch.no_grad():
                pr, pos = torch.sigmoid(logit), (tgt * valid).sum()
                info[f"prog_k{k}"] = float(e.item())
                info[f"prog_pos_k{k}"] = float(pos.item() / cnt.item())
                info[f"prog_p_pos_k{k}"] = float(((pr * tgt * valid).sum() / pos.clamp_min(1)).item())
                info[f"prog_p_neg_k{k}"] = float(((pr * (1 - tgt) * valid).sum() / ((1 - tgt) * valid).sum().clamp_min(1)).item())
            loss = e if loss is None else loss + e
        return loss / len(self.prog.horizons), info

    @torch.no_grad()
    def cf_heads(self, tok, action, alt, viol_min_k=3, posw=10.0):
        """What-if cost of the executed action from the violation heads and the no-progress head (arm H2s). The heads
        read the action, so the rule c_cf = c_observed + mu(h, a') - mu(h, a) gives the advantage
        A = p(h, a) - mean over the other actions a' of p(h, a').
        tok [B, N, Ttok, d], action [B, N, A] (executed, clipped), alt [M, B, N, A] (other actions of the policy).
        Violation part: sum of the 3 kinds, mean over the horizons >= viol_min_k (the shield acts on the next decision;
        the heads look at what builds up later); the logit is moved by -log(posw), the class weight of the loss.
        Returns (A_viol [B, N] or None, A_prog [B, N] or None, mean no-progress probability [B, N] or None)."""
        h_own, h_cls = tok[..., self.own, :], tok[..., 0, :]
        a_v = a_p = p_p = None
        if self.viol is not None:
            ks = [i for i, k in enumerate(self.viol.horizons) if k >= int(viol_min_k)] or [len(self.viol.horizons) - 1]
            sh = float(np.log(max(float(posw), 1e-6)))
            pv = lambda a: sum(torch.sigmoid(self.viol(i, h_own, h_cls, a) - sh).sum(-1) for i in ks) / len(ks)
            a_v = pv(action) - sum(pv(a) for a in alt) / len(alt)
        if self.prog is not None:
            n = len(self.prog.horizons)
            pp = lambda a: sum(torch.sigmoid(self.prog(i, h_own, h_cls, a)[..., 0]) for i in range(n)) / n
            p_p = pp(action)
            a_p = p_p - sum(pp(a) for a in alt) / len(alt)
        return a_v, a_p, p_p

    def turn_loss(self, enc, tok, state, tgts, grad=1.0):
        """Loss of the turn head. tok [B, N, Ttok, d] (with gradient), state [B, N, S] at t, tgts: one dict per
        horizon: target [B, N, K] (turn_targets), valid [B, N, K], actions [B, N, k * A] (own executed actions).
        The head reads the aircraft token output and the read-out token output (observation of the decision only).
        Smooth L1 loss in units of TURN_SCALE_DEG. Diagnostics per horizon: loss, loss of the "no turn" answer, share
        of the rows with a turn above TURN_SCALE_DEG, and both losses on those rows."""
        part = lambda x, g: x if g == 1.0 else x.detach() + g * (x - x.detach())
        sl = ac_token_slice(enc)
        h_row, h_cls = part(tok[..., sl, :], grad), part(tok[..., 0, :], grad)
        _, real = ac_rows(enc, state)
        loss, info = None, {}
        for i, (k, n) in enumerate(zip(self.turn.horizons, tgts)):
            mask = real & n["valid"]
            cnt = mask.sum().clamp_min(1)
            pred = self.turn(i, h_row, h_cls, n["actions"])[..., 0]
            err = nn.functional.smooth_l1_loss(pred, n["target"], reduction="none")
            e = (err * mask).sum() / cnt
            with torch.no_grad():
                base = nn.functional.smooth_l1_loss(torch.zeros_like(pred), n["target"], reduction="none")
                big = mask & (n["target"].abs() > 1.0)
                nb_ = big.sum().clamp_min(1)
                info[f"turn_k{k}"], info[f"turn_base_k{k}"] = float(e.item()), float(((base * mask).sum() / cnt).item())
                info[f"turn_share_k{k}"] = float(big.sum().item() / cnt.item())
                info[f"turn_big_k{k}"] = float(((err * big).sum() / nb_).item())
                info[f"turn_big_base_k{k}"] = float(((base * big).sum() / nb_).item())
            loss = e if loss is None else loss + e
        return loss / len(self.turn.horizons), info
