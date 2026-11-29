"""Unit tests of the trap target in rl_tf/aux_wm.py (CPU, seconds). Run: python -m tests_aux.test_aux_trap"""
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims

torch.manual_seed(0)
lid = dict(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, ac_tokens=10, zone_tokens=5,
           act_tokens=4, edge_tokens=8, ac_cpa=1, map_px=0, map_range_km=150.0, route_token=0)
dims = obs_dims(lid, 4)
args = dict(patch=4, d_model=128, n_heads=4, n_layers=3, features_dim=256, log_std_init=0.0, fourier=4, cls_token=1)
pol = build_policy(dims, args)
enc = pol.encoder
B, N, S = 6, 10, dims["state_dim"]
state = torch.randn(B, N, S) * 0.3
K, o = enc.k, S - enc.extra
state[..., o + K * enc.ac_f:] = state[..., o + K * enc.ac_f:].abs().clamp(max=1.0)
lidar = torch.rand(B, N, dims["lidar_ch"], dims["n_rays"])
aux = AuxWM(enc, (1, 3), feat=False, trap=True)
assert aux.feat is None and aux.own == 1 and abs(float(aux.trap.scale[0, 0]) - aux.TRAP_SCALE) < 1e-6
free = torch.rand(B, N).round(decimals=1)
nxt = []
for k in (1, 3):
    valid = torch.rand(B, N) > 0.3
    nxt.append(dict(free=(free + 0.2 * torch.randn(B, N)).clamp(0, 1), valid=valid, actions=torch.rand(B, N, 2 * k) * 2 - 1))

# 1. predictor at zero: loss = "no change" error; both horizons, backward in one go
_, _, _, tok = pol.forward_tokens(state, lidar)
loss, info = aux.trap_loss(tok, free, nxt, 1.0)
want = sum(float((((n["free"] - free) / 0.1).pow(2) * n["valid"]).sum() / n["valid"].sum()) for n in nxt) / 2
assert abs(float(loss) - want) < 1e-4, (float(loss), want)
assert abs(info["trap_k1"] - info["trap_base_k1"]) < 1e-5 and info["trap_pairs_k3"] == int(nxt[1]["valid"].sum())
loss.backward()
g_pred = sum(float(p.grad.abs().sum()) for p in aux.trap.parameters() if p.grad is not None)
assert g_pred > 0.0
print("1. zero predictor: loss", round(float(loss), 4), "= no-change error; predictor gradient", round(g_pred, 3))

# 2. gradient share 0: no gradient into the encoder, the predictor still learns
for p in aux.trap.net[0][-1].parameters():
    torch.nn.init.normal_(p, std=0.1)
pol.zero_grad(); aux.zero_grad()
_, _, _, tok = pol.forward_tokens(state, lidar)
l0, _ = aux.trap_loss(tok, free, nxt, 0.0)
l0.backward()
g_enc = sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None)
assert g_enc == 0.0 and sum(float(p.grad.abs().sum()) for p in aux.trap.parameters() if p.grad is not None) > 0.0
pol.zero_grad(); aux.zero_grad()
_, _, _, tok = pol.forward_tokens(state, lidar)
l1, _ = aux.trap_loss(tok, free, nxt, 1.0)
l1.backward()
g_enc1 = sum(float(p.grad.abs().sum()) for p in enc.parameters() if p.grad is not None)
assert g_enc1 > 0.0 and abs(float(l0) - float(l1)) < 1e-5
print("2. gradient share 0: encoder gradient 0; share 1: encoder gradient", round(g_enc1, 3), "; same loss value")

# 3. counterfactual trap term, hand-made predictor: the free share grows by 0.3 per unit of heading action
def fake(i, h_row, h_cls, actions):
    return (3.0 * actions[..., :1]).unsqueeze(-2).expand(*h_row.shape[:-1], 1)       # in units of 0.1
aux.trap.forward = fake
with torch.no_grad():
    _, _, _, tok = pol.forward_tokens(state, lidar)
    f_next = torch.full((B, N), 0.2)                   # trap risk observed: 1 - 0.2 / 0.5 = 0.6
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[0, 0] = False
    act = torch.zeros(B, N, 2)
    alt_good = torch.zeros(1, B, N, 2); alt_good[..., 0] = 0.5          # other action: +0.15 share -> risk 0.3
    alt_bad = torch.zeros(1, B, N, 2); alt_bad[..., 0] = -0.5           # other action: -0.15 share -> risk 0.9
    A_g, r = aux.cf_trap(tok, f_next, valid, act, alt_good)
    A_b, _ = aux.cf_trap(tok, f_next, valid, act, alt_bad)
assert torch.allclose(r[1], torch.full((N,), 0.6), atol=1e-5) and float(r[0, 0]) == 0.0
assert torch.allclose(A_g[1], torch.full((N,), 0.3), atol=1e-5), A_g[1]     # the executed action was worse: positive
assert torch.allclose(A_b[1], torch.full((N,), -0.3), atol=1e-5), A_b[1]    # the executed action was better: negative
assert float(A_g[0, 0]) == 0.0
print("3. counterfactual trap term: +0.3 when the other action keeps more headings free, -0.3 when fewer; 0 where not valid")
print("ALL TESTS PASSED")
