"""Unit tests of rl_tf/aux_wm.py (CPU, seconds). Run from bluesky_rl_transformer/: python -m tests_aux.test_aux_wm"""
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM, match_rows, pair_valid, ac_rows, ac_token_slice, risk, gather_rows
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims
from rl_tf.lidar import AC_FEATURES

torch.manual_seed(0)
np.random.seed(0)

# --- row matching, hand-made: T = 2, one environment, one aircraft, K = 3
nb = np.array([[5, 7, -1], [7, 5, 9], [9, -1, -1]], dtype=np.int16).reshape(3, 1, 1, 3)
m1 = match_rows(nb, 1)[:, 0, 0]
assert m1.tolist() == [[1, 0, -1], [-1, -1, 0]], m1
m2 = match_rows(nb, 2)[:, 0, 0]
assert m2.tolist() == [[-1, -1, -1], [-1, -1, -1]], m2
alive = np.array([1, 1, 0], bool).reshape(3, 1, 1)
done = np.array([0, 0], bool).reshape(2, 1, 1)
assert pair_valid(alive, done, 1)[:, 0, 0].tolist() == [True, False]
assert pair_valid(alive, done, 2)[:, 0, 0].tolist() == [False, False]
alive[:] = True
done[0] = True
assert pair_valid(alive, done, 1)[:, 0, 0].tolist() == [False, True]
assert pair_valid(alive, done, 2)[:, 0, 0].tolist() == [False, False]

# --- model settings of sa_route_ft_final
lid = dict(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, ac_tokens=10, zone_tokens=5,
           act_tokens=4, edge_tokens=8, ac_cpa=1, map_px=0, map_range_km=150.0, route_token=0)
dims = obs_dims(lid, 4)
args = dict(patch=4, d_model=128, n_heads=4, n_layers=3, features_dim=256, log_std_init=0.0, fourier=4, cls_token=1)
pol = build_policy(dims, args)
print("policy weights", sum(p.numel() for p in pol.parameters()))
enc = pol.encoder
B, N, K, S = 6, 10, enc.k, dims["state_dim"]
state = torch.randn(B, N, S) * 0.3
lidar = torch.rand(B, N, dims["lidar_ch"], dims["n_rays"])
o = S - enc.extra
state[..., o + K * enc.ac_f:o + K * enc.ac_f + K] = (torch.rand(B, N, K) > 0.3).float()      # real-row flags
# the other flag blocks must be valid 0 / 1 values too: set the whole tail after the aircraft block to 1
state[..., o + K * enc.ac_f + K:] = state[..., o + K * enc.ac_f + K:].abs().clamp(max=1.0)

# 1. forward_tokens gives the features and the distribution of forward_feats
with torch.no_grad():
    d0, v0, f0 = pol.forward_feats(state, lidar)
    d1, v1, f1, tok = pol.forward_tokens(state, lidar)
print("feature difference forward_tokens vs forward_feats", float((f0 - f1).abs().max()))
assert torch.allclose(f0, f1, atol=1e-5) and torch.allclose(d0.mean, d1.mean, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
assert tok.shape == (B, N, enc.n_tokens, 128), tok.shape
rows, real = ac_rows(enc, state)
assert rows.shape == (B, N, K, 8) and ac_token_slice(enc) == slice(32, 42), ac_token_slice(enc)

# 2. predictor at zero: feature loss = mean square of the real change / scale^2 = the "no change" error
aux = AuxWM(enc, (1, 3), feat=True, latent=True)
nxt = []
for k in (1, 3):
    st2 = state + 0.05 * torch.randn_like(state)
    st2[..., o + K * enc.ac_f:] = state[..., o + K * enc.ac_f:]
    idx = torch.stack([torch.randperm(K) for _ in range(B * N)]).reshape(B, N, K)
    idx[0, 0, :3] = -1
    nxt.append(dict(state=st2, lidar=lidar, idx=idx, valid=torch.rand(B, N) > 0.2, actions=torch.rand(B, N, 2 * k) * 2 - 1))
lf, ll, info = aux.losses(enc, tok, state, nxt)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
for k in (1, 3):
    assert abs(info[f"feat_k{k}"] - info[f"feat_base_k{k}"]) < 1e-6 and abs(info[f"lat_k{k}"] - info[f"lat_base_k{k}"]) < 1e-6
    assert abs(info[f"feat_base_k{k}"] - 1.0) < 1e-4 and abs(info[f"lat_base_k{k}"] - 1.0) < 1e-4   # scale = RMS of the change
# hand check of the feature target of horizon 1
n = nxt[0]
r2, _ = ac_rows(enc, n["state"])
mask = real & (n["idx"] >= 0) & n["valid"][..., None]
delta = gather_rows(r2, n["idx"]) - rows
b, a, j = [int(x[0]) for x in torch.nonzero(mask, as_tuple=True)]
assert torch.allclose(delta[b, a, j], r2[b, a, n["idx"][b, a, j]] - rows[b, a, j])

# 3. gradient share: 0 = no gradient into the encoder, predictors still learn; value unchanged
d1, v1, f1, tok = pol.forward_tokens(state, lidar)
for g in (0.0, 0.25, 1.0):
    pol.zero_grad(); aux.zero_grad()
    lf, ll, _ = aux.losses(enc, tok, state, nxt, g, g)
    (lf + ll).backward(retain_graph=True)
    ge = float(sum(p.grad.pow(2).sum() for p in enc.parameters() if p.grad is not None)) ** 0.5
    gp = float(sum(p.grad.pow(2).sum() for p in aux.predictor_parameters() if p.grad is not None)) ** 0.5
    print(f"gradient share {g}: loss {float((lf + ll).detach()):.5f}, encoder grad norm {ge:.5f}, predictor grad norm {gp:.5f}")
    if g == 0.0:
        assert ge == 0.0 and gp > 0.0

# 3b. first call of a new module (the scales are set inside) and backward in one go, as in the first update
aux2 = AuxWM(enc, (1, 3), feat=True, latent=True)
lf, ll, _ = aux2.losses(enc, tok, state, nxt, 0.2, 0.2)
(lf + ll).backward(retain_graph=True)
assert bool(aux2.feat.scale_set.all()) and bool(aux2.lat.scale_set.all())

# 4. counterfactual: predictor at zero -> advantage 0; risk formula
alt = torch.rand(8, B, N, 2) * 2 - 1
A, r_obs = aux.cf_advantage(enc, tok, state, nxt[0]["state"], nxt[0]["idx"], nxt[0]["valid"], nxt[0]["actions"], alt)
assert A.shape == (B, N) and float(A.abs().max()) < 1e-6, float(A.abs().max())
reach, margin = 59.26, 7.5 * 1.852
assert abs(float(risk(torch.tensor(0.0), torch.tensor(0.0), reach, margin, 120.0)) - 1.0) < 1e-6
assert float(risk(torch.tensor(0.0), torch.tensor(margin / reach), reach, margin, 120.0)) == 0.0
assert float(risk(torch.tensor(120.0 / 300.0), torch.tensor(0.0), reach, margin, 120.0)) < 1e-6
assert abs(float(risk(torch.tensor(60.0 / 300.0), torch.tensor(0.5 * margin / reach), reach, margin, 120.0)) - 0.25) < 1e-5
# a predictor that says "action 0 > 0 lowers the CPA distance": the advantage of a positive action is positive
with torch.no_grad():
    aux.feat.act[0].weight.zero_(); aux.feat.act[0].bias.zero_(); aux.feat.act[0].weight[0, 0] = 1.0
    for l in aux.feat.net[0]:
        if isinstance(l, torch.nn.Linear):
            l.weight.zero_(); l.bias.zero_()
    aux.feat.net[0][0].weight[0, 2 * 128] = 1.0            # hidden 0 = act embed 0 = action 0
    aux.feat.net[0][2].weight[0, 0] = 1.0
    aux.feat.net[0][4].weight[AC_FEATURES + 1, 0] = -5.0   # CPA distance falls with action 0 (GELU is monotone here)
    aux.feat.scale[0] = 1.0
st2 = nxt[0]["state"].clone()
r_next, _ = ac_rows(enc, st2)
r_next[..., AC_FEATURES] = 0.1                             # CPA in 30 s
r_next[..., AC_FEATURES + 1] = 0.5 * margin / reach        # at half the margin (r_next is a view of st2)
act = torch.zeros(B, N, 2); act[..., 0] = 0.8
A, r_obs = aux.cf_advantage(enc, tok, state, st2, nxt[0]["idx"], nxt[0]["valid"], act, torch.zeros(8, B, N, 2))
ok = nxt[0]["valid"] & (real & (nxt[0]["idx"] >= 0)).any(-1)
print("counterfactual advantage, action +0.8 against 0 (risk-raising action):", float(A[ok].mean()), "observed risk", float(r_obs[ok].mean()))
assert bool((A[ok] > 0).all()) and bool((A[~nxt[0]["valid"]] == 0).all())   # the executed action raised the risk
print("ALL TESTS PASSED")
