"""Unit tests of the turn head (rl_tf/aux_wm.py, arm SA-H2s). Run: python -m tests_aux.test_aux_turn"""
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM, turn_targets, TURN_SCALE_DEG
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims

# targets, hand-made: T = 5, one environment, one own aircraft, K = 2 rows. Aircraft 100 turns 30 deg from step 2 to 3
# and changes its row at step 3; aircraft 101 keeps 350 deg, then 10 deg at step 4 (wrap: +20), and leaves at step 5.
nb = np.full((6, 1, 1, 2), -1, np.int16); trk = np.full((6, 1, 1, 2), -1000.0, np.float32)
for t in range(6):
    a, b = (0, 1) if t < 3 else (1, 0)                 # rows of aircraft 100 and 101
    nb[t, 0, 0, a], trk[t, 0, 0, a] = 100, (90.0 if t < 3 else 120.0)
    if t < 5:
        nb[t, 0, 0, b], trk[t, 0, 0, b] = 101, (350.0 if t < 4 else 10.0)
alive = np.ones((6, 1, 1), bool); done = np.zeros((5, 1, 1), bool)
tg, v = turn_targets(trk, nb, alive, done, 1)
assert v[:, 0, 0, 0].tolist() == [True, True, True, True, False], v[:, 0, 0, 0]      # row 0: 100, 100, 100, 101, 101 (gone at 5)
assert np.allclose(tg[:, 0, 0, 0] * TURN_SCALE_DEG, [0, 0, 30, 20, 0]), tg[:, 0, 0, 0]
assert v[:, 0, 0, 1].tolist() == [True, True, True, True, True] and np.allclose(tg[:, 0, 0, 1] * TURN_SCALE_DEG, [0, 0, 0, 0, 0])
tg3, v3 = turn_targets(trk, nb, alive, done, 3)
assert np.allclose(tg3[:3, 0, 0, 0] * TURN_SCALE_DEG, [30, 30, 30]) and v3[:3, 0, 0, 0].all() and not v3[3:, 0, 0, 0].any()
done2 = done.copy(); done2[2] = True
assert not turn_targets(trk, nb, alive, done2, 1)[1][2].any()
print("1. targets: same aircraft across a row change, wrap at 360 deg, not valid when the aircraft leaves or the environment ends")

torch.manual_seed(0)
lid = dict(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, ac_tokens=10, zone_tokens=5,
           act_tokens=4, edge_tokens=8, ac_cpa=1, map_px=0, map_range_km=150.0, route_token=0)
dims = obs_dims(lid, 4)
pol = build_policy(dims, dict(patch=4, d_model=128, n_heads=4, n_layers=3, features_dim=256, log_std_init=0.0, fourier=4, cls_token=1))
B, N, S = 4, 1, dims["state_dim"]
state = torch.randn(B, N, S) * 0.3
K, o = pol.encoder.k, S - pol.encoder.extra
state[..., o + K * pol.encoder.ac_f:] = state[..., o + K * pol.encoder.ac_f:].abs().clamp(max=1.0)
state[..., o + K * pol.encoder.ac_f:o + K * pol.encoder.ac_f + K] = 1.0        # all rows real
lidar = torch.rand(B, N, dims["lidar_ch"], dims["n_rays"])
aux = AuxWM(pol.encoder, (1,), feat=False, turn=(1, 3, 6))
assert aux.turn is not None and len(aux.turn.net) == 3
tgts = [dict(target=torch.randn(B, N, K), valid=torch.rand(B, N, K) > 0.3, actions=torch.rand(B, N, 2 * k) * 2 - 1) for k in (1, 3, 6)]
_, _, _, tok = pol.forward_tokens(state, lidar)
loss, info = aux.turn_loss(pol.encoder, tok, state, tgts, 1.0)
assert abs(info["turn_k1"] - info["turn_base_k1"]) < 1e-6           # the head starts at "no turn"
for _ in range(3):                                                  # the head leaves zero after a few predictor steps
    opt = torch.optim.SGD(aux.predictor_parameters(), lr=0.5)
    opt.zero_grad(); aux.turn_loss(pol.encoder, tok.detach(), state, tgts, 1.0)[0].backward(); opt.step()
pol.zero_grad()
loss, info = aux.turn_loss(pol.encoder, tok, state, tgts, 1.0)
loss.backward()
ge = sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None)
assert torch.isfinite(loss) and ge > 0 and info["turn_k1"] < info["turn_base_k1"] and "turn_big_k6" in info
pol.zero_grad()
_, _, _, tok = pol.forward_tokens(state, lidar)
aux.turn_loss(pol.encoder, tok, state, tgts, 0.0)[0].backward()
assert sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None) == 0.0
print("2. loss starts at the 'no turn' value, falls with predictor steps, gradient into the encoder with share 1 and none with share 0")
print("ALL TESTS PASSED")
