"""Unit tests of the violation heads (rl_tf/aux_wm.py). Run: python -m tests_aux.test_aux_viol"""
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM, viol_targets
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims

# targets, hand-made: T = 6, one environment, one aircraft; event at step 3; environment end at step 1
ev = np.zeros((6, 1, 1, 3), np.float32); ev[3, 0, 0, 0] = 1.0; ev[1, 0, 0, 2] = 1.0
alive = np.ones((7, 1, 1), bool); done = np.zeros((6, 1, 1), bool); done[1] = True
t1, v1 = viol_targets(ev, alive, done, 1)
assert t1[:, 0, 0, 0].tolist() == [0, 0, 0, 1, 0, 0] and t1[:, 0, 0, 2].tolist() == [0, 1, 0, 0, 0, 0] and v1[:, 0, 0].all()
t3, v3 = viol_targets(ev, alive, done, 3)
# k = 3: step 0 sees steps 0-1 only (the environment ends at step 1): sector event at 1 yes, intrusion at 3 no
assert t3[:, 0, 0, 0].tolist() == [0, 0, 1, 1, 0, 0], t3[:, 0, 0, 0]
assert t3[:, 0, 0, 2].tolist() == [1, 1, 0, 0, 0, 0], t3[:, 0, 0, 2]
assert v3[:, 0, 0].tolist() == [True, True, True, True, False, False]
alive2 = alive.copy(); alive2[2:] = False
assert viol_targets(ev, alive2, done, 1)[1][:, 0, 0].tolist() == [True, True, False, False, False, False]
print("1. targets: window stops at the environment end; the last k - 1 steps of the rollout are not valid")

torch.manual_seed(0)
lid = dict(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, ac_tokens=10, zone_tokens=5,
           act_tokens=4, edge_tokens=8, ac_cpa=1, map_px=0, map_range_km=150.0, route_token=0)
dims = obs_dims(lid, 4)
pol = build_policy(dims, dict(patch=4, d_model=128, n_heads=4, n_layers=3, features_dim=256, log_std_init=0.0, fourier=4, cls_token=1))
B, N, S = 4, 10, dims["state_dim"]
state = torch.randn(B, N, S) * 0.3
K, o = pol.encoder.k, S - pol.encoder.extra
state[..., o + K * pol.encoder.ac_f:] = state[..., o + K * pol.encoder.ac_f:].abs().clamp(max=1.0)
lidar = torch.rand(B, N, dims["lidar_ch"], dims["n_rays"])
aux = AuxWM(pol.encoder, (1,), feat=False, viol=(1, 3, 6, 12))
assert aux.viol is not None and len(aux.viol.net) == 4
act = torch.rand(B, N, 2) * 2 - 1
tg = [((torch.rand(B, N, 3) > 0.8).float(), torch.rand(B, N) > 0.2) for _ in range(4)]
_, _, _, tok = pol.forward_tokens(state, lidar)
loss, info = aux.viol_loss(tok, act, tg, 1.0, 10.0)
loss.backward()
ge = sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None)
assert torch.isfinite(loss) and ge > 0 and "viol_k12" in info and 0.0 <= info["viol_p_pos_k1"] <= 1.0
pol.zero_grad(); aux.zero_grad()
_, _, _, tok = pol.forward_tokens(state, lidar)
aux.viol_loss(tok, act, tg, 0.0, 10.0)[0].backward()
assert sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None) == 0.0
pr = aux.viol_prob(tok.detach(), act)
assert pr.shape == (4, B, N, 3) and float(pr.min()) >= 0.0 and float(pr.max()) <= 1.0
print("2. loss finite, gradient into the encoder with share 1 and none with share 0; probabilities [H, B, N, 3]")
print("ALL TESTS PASSED")
