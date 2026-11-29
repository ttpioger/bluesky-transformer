"""Networks: Transformer encoder over lidar ray tokens, actor head, attention critic.

Layout of the reference method (avbiswas/navigation-mappo-rl): one observation encoder shared by the
actor and the critic; actor MLP (64, 64, tanh) with a tanh mean and a state-independent log_std;
centralized critic with one multi-head attention layer over the aircraft encodings.
The change: the Conv1d stack over the lidar scan is replaced by a Transformer over ray tokens.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.distributions import Normal, Categorical


class HybridHeading:
    """Action distribution of the discrete heading head (2026-11-23): heading = categorical over K bins (offsets
    -1 ... +1 of the action mapping, i.e. -90 ... +90 deg in 10 deg steps for K = 19); speed = Normal. Same interface
    as Normal for the PPO code: mean, sample(), log_prob(x) [..., 2], entropy() [..., 2]; pick(i, j) for one aircraft.
    A heading value x0 is mapped to its nearest bin."""

    def __init__(self, logits, mu, std):
        self.logits, self.mu, self.std = logits, mu, std
        self.k = logits.shape[-1]
        self.bins = torch.linspace(-1.0, 1.0, self.k, device=logits.device, dtype=mu.dtype)
        self.cat, self.nrm = Categorical(logits=logits), Normal(mu, std)

    @property
    def mean(self):
        return torch.stack([self.bins[self.logits.argmax(-1)], self.mu], -1)

    def sample(self):
        return torch.stack([self.bins[self.cat.sample()], self.nrm.sample()], -1)

    def index(self, x0):
        return ((x0.clamp(-1.0, 1.0) + 1.0) * (self.k - 1) / 2.0).round().long()

    def log_prob(self, x):
        return torch.stack([self.cat.log_prob(self.index(x[..., 0])), self.nrm.log_prob(x[..., 1])], -1)

    def entropy(self):
        return torch.stack([self.cat.entropy(), self.nrm.entropy()], -1)

    def pick(self, i, j):
        return HybridHeading(self.logits[i, j], self.mu[i, j], self.std[i, j])


class LidarTransformerEncoder(nn.Module):
    """Tokens: one per patch of `patch` adjacent rays (all frames and channels of these rays), plus one
    token from the own-aircraft state. Self-attention over all tokens. The output of the state token,
    joined with the state encoding, goes through the dense layer of the reference encoder.

    state [B, S] and lidar [B, C, R] -> features [B, features_dim].

    ac_tokens = K > 0 (2026-11-12): the state ends with K rows of AC_FEATURES values and K flags (Lidar.aircraft_tokens).
    Each row becomes one more token (a small MLP plus one learned "aircraft" vector, no position vector: the
    rows are a set). An empty row is masked: no token attends to it. K = 0 gives the encoder of before.

    zone_tokens = Z > 0 (2026-11-12): after the aircraft rows the state has Z restricted-area rows, Z flags and one
    goal row (Lidar.zone_tokens_vec). Each area row is one token (MLP plus one learned "area" vector, empty rows
    masked); the goal row is one token (MLP plus one learned "goal" vector).
    act_tokens = H > 0 (2026-11-12): the state then ends with the last H own actions (H rows of turn and speed, H
    flags; ObsBuilder). Each row is one token (MLP plus one learned vector per place in time, empty rows masked).
    edge_tokens = E > 0 (2026-11-12): the state then ends with E sector-edge rows and E flags (Lidar.edge_tokens_vec).
    Each row is one token (MLP plus one learned vector per direction bin, empty rows masked).
    ac_cpa = 1: an aircraft row has 2 more values (closest point of approach).
    fourier = F > 0: the input of the aircraft, area, goal and edge MLPs is the row plus sin and cos of each value
    at the frequencies pi * 2^j, j = 0..F-1 (the rows are small numbers; this separates near values).
    cls_token = 1: one learned read-out token at place 0; its output replaces the output of the own-state token.
    map_px = P > 0 (2026-11-13): the state ends with the map block (Lidar.map_vec): the time-left share, then a
    MAP_CHANNELS x P x P image. The image is cut into (P / map_patch)^2 square patches; each patch is one token
    (one linear layer, as the patch embedding of ViT, plus one learned vector per patch place). The time-left
    share goes into the own-state network (one more input).
    All options at 0 give the encoder of before, with the same start weights.

    Token order: [read-out], own state, lidar patches, aircraft, areas, goal, actions, edges, map patches.
    n_rays = 0: no lidar tokens and no lidar weights (the lidar input is [B, C, 0]).
    token_outputs() gives the output of each token (masked JEPA, rl_tf/jepa.py).
    """

    def __init__(self, state_dim, lidar_ch, n_rays, patch=4, d_model=64, n_heads=4, n_layers=2,
                 state_hidden=128, features_dim=256, ac_tokens=0, zone_tokens=0, act_tokens=0,
                 edge_tokens=0, ac_cpa=0, fourier=0, cls_token=0, map_px=0, map_patch=8, route_token=0):
        super().__init__()
        from .lidar import (AC_FEATURES, ZONE_FEATURES, GOAL_FEATURES, ACT_FEATURES, EDGE_FEATURES, CPA_FEATURES,
                            MAP_CHANNELS, extra_dim, map_len)
        self.k, self.ac_f = int(ac_tokens), AC_FEATURES + CPA_FEATURES * int(bool(ac_cpa))
        self.e, self.edge_f, self.four, self.cls = int(edge_tokens), EDGE_FEATURES, int(fourier), int(bool(cls_token))
        self.z, self.zone_f, self.goal_f = int(zone_tokens), ZONE_FEATURES, GOAL_FEATURES
        self.h, self.act_f = int(act_tokens), ACT_FEATURES
        self.mp, self.map_len = int(map_px), map_len(map_px)
        self.r = int(bool(route_token)) if self.z else 0                # route token after the goal token (2026-11-22)
        self.extra = extra_dim(self.k, self.z, self.h, self.e, ac_cpa, self.mp, route_token)
        w = 1 + 2 * self.four                                           # input values per row value
        state_dim = state_dim - self.extra                              # size of the own state alone
        if n_rays % patch:
            raise ValueError("n_rays must be a multiple of patch")
        self.patch, self.n_tok, self.out_dim, self.d_model = patch, n_rays // patch, features_dim, d_model
        if self.n_tok:                                 # n_rays = 0 (2026-11-13): no lidar, no lidar tokens
            self.patch_embed = nn.Linear(lidar_ch * patch, d_model)
            self.pos = nn.Parameter(torch.zeros(1, self.n_tok, d_model))   # ray direction of each token
            nn.init.trunc_normal_(self.pos, std=0.02)
        self.state_net = nn.Sequential(nn.Linear(state_dim + int(self.mp > 0), state_hidden), nn.ReLU(),
                                       nn.Linear(state_hidden, state_hidden), nn.ReLU())
        self.state_token = nn.Linear(state_hidden, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dense = nn.Sequential(nn.Linear(d_model + state_hidden, features_dim), nn.ReLU(),
                                   nn.Linear(features_dim, features_dim), nn.ReLU())
        if self.k:                                     # made last: the weights of the other layers start as before
            self.ac_embed = nn.Sequential(nn.Linear(self.ac_f * w, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.ac_type = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.ac_type, std=0.02)
        mlp = lambda n: nn.Sequential(nn.Linear(n, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        if self.z:
            self.zone_embed, self.goal_embed = mlp(ZONE_FEATURES * w), mlp(GOAL_FEATURES * w)
            self.zone_type, self.goal_type = (nn.Parameter(torch.zeros(1, 1, d_model)) for _ in range(2))
            nn.init.trunc_normal_(self.zone_type, std=0.02)
            nn.init.trunc_normal_(self.goal_type, std=0.02)
        if self.h:
            self.act_embed = mlp(ACT_FEATURES)
            self.act_pos = nn.Parameter(torch.zeros(1, self.h, d_model))    # place in time of each action
            nn.init.trunc_normal_(self.act_pos, std=0.02)
        if self.e:
            self.edge_embed = mlp(EDGE_FEATURES * w)
            self.edge_pos = nn.Parameter(torch.zeros(1, self.e, d_model))   # direction bin of each edge token
            nn.init.trunc_normal_(self.edge_pos, std=0.02)
        if self.cls:
            self.cls_tok = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_tok, std=0.02)
        if self.four:
            self.register_buffer("freqs", torch.pi * 2.0 ** torch.arange(self.four, dtype=torch.float32))
        self.n_map = 0
        if self.mp:                                    # made last: the weights of the other layers start as before
            if self.mp % map_patch:
                raise ValueError("map_px must be a multiple of map_patch")
            self.map_c, self.map_patch, self.map_g = MAP_CHANNELS, int(map_patch), self.mp // int(map_patch)
            self.n_map = self.map_g ** 2
            self.map_embed = nn.Linear(MAP_CHANNELS * self.map_patch ** 2, d_model)
            self.map_pos = nn.Parameter(torch.zeros(1, self.n_map, d_model))    # place of each patch in the image
            nn.init.trunc_normal_(self.map_pos, std=0.02)
        if self.r:                                     # made last: the other weights start as before; the route row
            self.route_type = nn.Parameter(torch.zeros(1, 1, d_model))     # uses the goal embedding + its own type
            nn.init.trunc_normal_(self.route_type, std=0.02)
        self.n_tokens = (self.cls + 1 + self.n_tok + self.k + (self.z + 1 + self.r if self.z else 0) + self.h + self.e
                         + self.n_map)
        self.lidar_start, self.map_start = self.cls + 1, self.n_tokens - self.n_map     # place of the first token

    def ff(self, x):
        """Row values [..., f] -> [..., f * (1 + 2F)]: the values, then sin and cos at each frequency."""
        if not self.four:
            return x
        a = (x.unsqueeze(-1) * self.freqs).flatten(-2)
        return torch.cat([x, a.sin(), a.cos()], dim=-1)

    def tokens(self, lidar):
        b, c, r = lidar.shape
        if not self.n_tok:                             # no lidar: an empty token list
            return lidar.new_zeros(b, 0, self.d_model)
        x = lidar.reshape(b, c, self.n_tok, self.patch).permute(0, 2, 1, 3).reshape(b, self.n_tok, c * self.patch)
        return self.patch_embed(x) + self.pos

    def map_tokens(self, img):
        """Image values [B, C * P * P] (channel first) -> patch tokens [B, G * G, d], row-major (row 0 = ahead)."""
        b, c, g, p = img.shape[0], self.map_c, self.map_g, self.map_patch
        x = img.reshape(b, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, c * p * p)
        return self.map_embed(x) + self.map_pos

    def forward(self, state, lidar):
        if not (self.extra or self.cls):
            s = self.state_net(state)
            x = torch.cat([self.state_token(s).unsqueeze(1), self.tokens(lidar)], dim=1)
            x = self.blocks(x)
            return self.dense(torch.cat([self.norm(x[:, 0]), s], dim=1))
        x, pad, s = self.embed(state, lidar)
        x = self.blocks(x, src_key_padding_mask=pad)
        return self.dense(torch.cat([self.norm(x[:, 0]), s], dim=1))

    def forward_tokens(self, state, lidar):
        """forward plus the output of each token [B, T, d] from the same pass (world-model loss, 2026-11-25).
        Needs the token inputs (extra) or the read-out token; the features are those of forward."""
        x, pad, s = self.embed(state, lidar)
        x = self.norm(self.blocks(x, src_key_padding_mask=pad))
        return self.dense(torch.cat([x[:, 0], s], dim=1)), x

    def token_outputs(self, state, lidar, hide=None):
        """Output of each token after the blocks and the last norm [B, T, d], and the empty-row mask [B, T].
        hide [B, T] bool: no token attends to these tokens (they are out of the context; masked JEPA)."""
        x, pad, _ = self.embed(state, lidar)
        x = self.blocks(x, src_key_padding_mask=pad if hide is None else pad | hide)
        return self.norm(x), pad

    def embed(self, state, lidar):
        """Input tokens [B, T, d], empty-row mask [B, T] (True = no token there), own-state encoding [B, hidden]."""
        b, o = state.shape[0], state.shape[1] - self.extra
        own = state[:, :o]
        if self.mp:                                    # time-left share: first value of the map block
            m0 = state.shape[1] - self.map_len
            own = torch.cat([own, state[:, m0:m0 + 1]], dim=1)
        s = self.state_net(own)
        toks = [self.state_token(s).unsqueeze(1), self.tokens(lidar)]
        pads = [torch.zeros(b, 1 + self.n_tok + self.cls, dtype=torch.bool, device=state.device)]
        if self.cls:
            toks.insert(0, self.cls_tok.expand(b, -1, -1))             # place 0 = the read-out

        def rows(o, n, f):                             # n rows of f values, then n flags -> rows, empty mask, new offset
            return (state[:, o:o + n * f].reshape(b, n, f), state[:, o + n * f:o + n * (f + 1)] < 0.5, o + n * (f + 1))

        if self.k:
            ac, empty, o = rows(o, self.k, self.ac_f)                    # empty [B, K]: True = no aircraft
            toks.append(self.ac_embed(self.ff(ac)) + self.ac_type)
            pads.append(empty)
        if self.z:
            zone, empty, o = rows(o, self.z, self.zone_f)
            toks += [self.zone_embed(self.ff(zone)) + self.zone_type,
                     self.goal_embed(self.ff(state[:, o:o + self.goal_f])).unsqueeze(1) + self.goal_type]
            pads += [empty, torch.zeros(b, 1, dtype=torch.bool, device=state.device)]
            o += self.goal_f
            if self.r:
                toks.append(self.goal_embed(self.ff(state[:, o:o + self.goal_f])).unsqueeze(1) + self.route_type)
                pads.append(torch.zeros(b, 1, dtype=torch.bool, device=state.device))
                o += self.goal_f
        if self.h:
            act, empty, o = rows(o, self.h, self.act_f)
            toks.append(self.act_embed(act) + self.act_pos)
            pads.append(empty)
        if self.e:
            edge, empty, o = rows(o, self.e, self.edge_f)
            toks.append(self.edge_embed(self.ff(edge)) + self.edge_pos)
            pads.append(empty)
        if self.mp:
            toks.append(self.map_tokens(state[:, o + 1:o + self.map_len]))
            pads.append(torch.zeros(b, self.n_map, dtype=torch.bool, device=state.device))
        return torch.cat(toks, dim=1), torch.cat(pads, dim=1), s


class AttentionCritic(nn.Module):
    """Centralized critic of the reference: query, key and value projections, one multi-head attention
    layer over the aircraft encodings, mean over the aircraft, then an MLP: one value per environment.
    No mask: as in the reference (black_death), a finished aircraft enters with its zero observation."""

    def __init__(self, features_dim, hidden=64, n_heads=4):
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(features_dim, hidden) for _ in range(3))
        self.mha = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.layers = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, feats):
        """feats [B, N, F] -> values [B]."""
        a, _ = self.mha(self.query(feats), self.key(feats), self.value(feats), need_weights=False)
        return self.layers(a.mean(dim=1)).squeeze(-1)


class Policy(nn.Module):
    def __init__(self, state_dim, lidar_ch, n_rays, action_dim=2, patch=4, d_model=64, n_heads=4, n_layers=2,
                 features_dim=256, hidden=64, log_std_init=0.0, ac_tokens=0, zone_tokens=0, act_tokens=0,
                 edge_tokens=0, ac_cpa=0, fourier=0, cls_token=0, map_px=0, map_patch=8, route_token=0, heading_bins=0):
        super().__init__()
        self.encoder = LidarTransformerEncoder(state_dim, lidar_ch, n_rays, patch, d_model, n_heads, n_layers,
                                               features_dim=features_dim, ac_tokens=ac_tokens,
                                               zone_tokens=zone_tokens, act_tokens=act_tokens,
                                               edge_tokens=edge_tokens, ac_cpa=ac_cpa, fourier=fourier,
                                               cls_token=cls_token, map_px=map_px, map_patch=map_patch,
                                               route_token=route_token)
        self.heading_bins = int(heading_bins)
        if self.heading_bins:                          # discrete heading head (2026-11-23): trunk + 2 output heads
            self.actor = nn.Sequential(nn.Linear(features_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                       nn.Tanh())
            self.head_h = nn.Linear(hidden, self.heading_bins)
            self.head_s = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())
        else:
            self.actor = nn.Sequential(nn.Linear(features_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                       nn.Tanh(), nn.Linear(hidden, action_dim), nn.Tanh())
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))
        self.critic = AttentionCritic(features_dim, hidden)

    def forward(self, state, lidar):
        """state [B, N, S], lidar [B, N, C, R] -> Normal over actions [B, N, A], value [B] (one per environment)."""
        d, v, _ = self.forward_feats(state, lidar)
        return d, v

    def forward_feats(self, state, lidar):
        """forward plus the encoder features [B, N, F] (the cost critics of the Lagrangian read them)."""
        b, n = state.shape[:2]
        f = self.encoder(state.reshape(b * n, -1), lidar.reshape(b * n, *lidar.shape[2:])).reshape(b, n, -1)
        if self.heading_bins:
            z = self.actor(f)
            mu = self.head_s(z)[..., 0]
            std = self.log_std[1].clamp(-20.0, 2.0).exp().expand_as(mu)
            return HybridHeading(self.head_h(z), mu, std), self.critic(f), f
        mean = self.actor(f)
        std = self.log_std.clamp(-20.0, 2.0).exp().expand_as(mean)     # clamp of the reference
        return Normal(mean, std), self.critic(f), f

    def forward_tokens(self, state, lidar):
        """forward_feats plus the token outputs [B, N, T, d] of the same encoder pass (world-model loss, 2026-11-25).
        Continuous action head only."""
        if self.heading_bins:
            raise ValueError("the world-model loss needs the continuous action head (--heading-bins 0)")
        b, n = state.shape[:2]
        f, tok = self.encoder.forward_tokens(state.reshape(b * n, -1), lidar.reshape(b * n, *lidar.shape[2:]))
        f, tok = f.reshape(b, n, -1), tok.reshape(b, n, *tok.shape[1:])
        mean = self.actor(f)
        std = self.log_std.clamp(-20.0, 2.0).exp().expand_as(mean)
        return Normal(mean, std), self.critic(f), f, tok

    @torch.no_grad()
    def act(self, state, lidar, deterministic=False, return_feats=False, return_dist=False):
        """Returns raw action [B, N, A], log-prob [B, N], value [B, N] (the environment value, repeated per aircraft);
        with return_feats also the encoder features [B, N, F]; with return_dist (heading mask) also the action
        distribution, at the end."""
        d, v, f = self.forward_feats(state, lidar)
        raw = d.mean if deterministic else d.sample()
        out = (raw, d.log_prob(raw).sum(-1), v[:, None].expand(-1, state.shape[1]))
        out = out + (f,) if return_feats else out
        return out + (d,) if return_dist else out


def n_params(module):
    return sum(p.numel() for p in module.parameters())


NET_KEYS = ["patch", "d_model", "n_heads", "n_layers", "features_dim", "log_std_init"]


def build_policy(dims, args):
    return Policy(dims["state_dim"], dims["lidar_ch"], dims["n_rays"], ac_tokens=dims.get("ac_tokens", 0),
                  zone_tokens=dims.get("zone_tokens", 0), act_tokens=dims.get("act_tokens", 0),
                  edge_tokens=dims.get("edge_tokens", 0), ac_cpa=dims.get("ac_cpa", 0),
                  fourier=args.get("fourier", 0), cls_token=args.get("cls_token", 0),
                  map_px=dims.get("map_px", 0), map_patch=args.get("map_patch", 8),
                  route_token=dims.get("route_token", 0), heading_bins=args.get("heading_bins", 0) or 0, **{k: args[k] for k in NET_KEYS})


def save_checkpoint(path, policy, args, dims, extra=None):
    torch.save({"policy": policy.state_dict(), "args": dict(args), "dims": dict(dims),
                "n_params": n_params(policy), **(extra or {})}, path)


ENC_KEYS = ["patch", "d_model", "n_heads", "n_layers", "features_dim", "fourier", "cls_token"]


def save_encoder(path, encoder, args, dims, extra=None):
    """Encoder alone (JEPA pretraining, 2026-11-13). args and dims must be those of scripts.train."""
    torch.save({"encoder": encoder.state_dict(), "args": dict(args), "dims": dict(dims),
                "n_params_encoder": n_params(encoder), **(extra or {})}, path)


def encoder_mismatch(ck_args, ck_dims, args, dims):
    """Names of the encoder settings that differ between a checkpoint and a run ([] = the same encoder).
    A key that a checkpoint does not have is 0 (checkpoint from before the flag). The map settings
    (map_patch, map_range_km) count only when the map image is on."""
    bad = [k for k in ENC_KEYS if ck_args.get(k, 0) != args.get(k, 0)]
    bad += [k for k in dims if ck_dims.get(k, 0) != dims[k]]
    if dims.get("map_px", 0):
        bad += [k for k, d in [("map_patch", 8), ("map_range_km", 150.0)] if ck_args.get(k, d) != args.get(k, d)]
    return bad


def load_encoder(policy, path, dims, args):
    """Copy a saved encoder into policy.encoder. The token and network settings must be equal; else ValueError.
    `path` can also be a full policy checkpoint (key "policy"): then its encoder part is used."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    bad = encoder_mismatch(ck["args"], ck["dims"], args, dims)
    if bad:
        raise ValueError(f"{path}: encoder settings differ from this run: {bad}")
    if "encoder" in ck:
        state = ck["encoder"]
    else:
        state = {k[len("encoder."):]: v for k, v in ck["policy"].items() if k.startswith("encoder.")}
    policy.encoder.load_state_dict(state)
    return ck


def load_actor(policy, path, dims, args):
    """Copy encoder, actor and log_std of a saved policy (scripts.train) into `policy`; the critic keeps its start
    weights (2026-11-13: chain of multi-agent runs, single agent -> multi agent). Settings must be equal; else
    ValueError. The observation does not depend on the number of aircraft, so the setting may differ."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "policy" not in ck:
        raise ValueError(f"{path}: not a policy checkpoint (an encoder file needs --init-encoder)")
    bad = encoder_mismatch(ck["args"], ck["dims"], args, dims)
    new_route = dims.get("route_token", 0) and not ck["dims"].get("route_token", 0)
    if new_route:                                      # start a route-token run from a run without it (2026-11-22):
        from .lidar import GOAL_FEATURES               # the state has one more row; route_type starts new
        bad = [k for k in bad if k not in ("route_token", "state_dim")]
        if ck["dims"]["state_dim"] + GOAL_FEATURES != dims["state_dim"]:
            bad.append("state_dim")
    if bad:
        raise ValueError(f"{path}: encoder settings differ from this run: {bad}")
    state = {k: v for k, v in ck["policy"].items() if k.startswith(("encoder.", "actor.", "head_")) or k == "log_std"}
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if new_route:
        missing = [k for k in missing if k != "encoder.route_type"]
    if unexpected or any(not k.startswith("critic.") for k in missing):
        raise ValueError(f"{path}: weights do not fit: missing {missing}, unexpected {unexpected}")
    return ck


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = build_policy(ck["dims"], ck["args"]).to(device)
    policy.load_state_dict(ck["policy"])
    return policy, ck
