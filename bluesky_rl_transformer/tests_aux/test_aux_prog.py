"""Unit tests of the no-progress head and the head what-if cost (rl_tf/aux_wm.py, arm H2s).
Run: python -m tests_aux.test_aux_prog"""
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM, prog_targets
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims

# targets, hand-made: T = 8, one environment, one aircraft. The measure falls 1.5 km per decision for 4 decisions,
# then stays (orbit). min 0.2 km per decision.
gd = np.array([100.0, 98.5, 97.0, 95.5, 94.0, 94.0, 94.1, 94.0], np.float32).reshape(8, 1, 1)
alive = np.ones((9, 1, 1), bool); done = np.zeros((8, 1, 1), bool)
t2, v2 = prog_targets(gd, alive, done, 2, 0.2)
assert v2[:, 0, 0].tolist() == [True] * 6 + [False] * 2, v2[:, 0, 0]
assert t2[:, 0, 0].tolist() == [0, 0, 0, 0, 1, 1, 0, 0], t2[:, 0, 0]          # steps 3 -> 5: fall 1.5 km >= 0.4: progress
done2 = done.copy(); done2[4] = True                                            # the environment ends at step 4
t2b, v2b = prog_targets(gd, alive, done2, 2, 0.2)
assert v2b[:, 0, 0].tolist() == [True, True, True, False, False, True, False, False], v2b[:, 0, 0]
gd3 = gd.copy(); gd3[5] = -1.0                                                  # value not known at step 5
t2c, v2c = prog_targets(gd3, alive, done, 2, 0.2)
assert v2c[:, 0, 0].tolist() == [True, True, True, False, True, False, False, False] and t2c[3, 0, 0] == 0.0
print("1. targets: no progress = fall below min x k; not valid over an environment end, at the rollout end, unknown value")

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
aux = AuxWM(pol.encoder, (1,), feat=False, viol=(1, 3, 6, 12), prog=(6, 12))
assert aux.prog is not None and len(aux.prog.net) == 2 and aux.prog.net[0][-1].out_features == 1
assert any(p is q for p in aux.predictor_parameters() for q in aux.prog.parameters())
act = torch.rand(B, N, 2) * 2 - 1
tg = [((torch.rand(B, N) > 0.7).float(), torch.rand(B, N) > 0.2) for _ in range(2)]
_, _, _, tok = pol.forward_tokens(state, lidar)
loss, info = aux.prog_loss(tok, act, tg, 1.0)
loss.backward()
ge = sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None)
assert torch.isfinite(loss) and ge > 0 and "prog_k12" in info and 0.0 <= info["prog_p_pos_k6"] <= 1.0
pol.zero_grad(); aux.zero_grad()
_, _, _, tok = pol.forward_tokens(state, lidar)
aux.prog_loss(tok, act, tg, 0.0)[0].backward()
assert sum(float(p.grad.abs().sum()) for p in pol.encoder.parameters() if p.grad is not None) == 0.0
print("2. loss finite, gradient into the encoder with share 1 and none with share 0")

tok = tok.detach()
alt = torch.rand(8, B, N, 2) * 2 - 1
av, ap, pp = aux.cf_heads(tok, act, alt, 3, 10.0)
assert av.shape == (B, N) and ap.shape == (B, N) and float(pp.min()) >= 0.0 and float(pp.max()) <= 1.0
same = act.unsqueeze(0).expand(8, B, N, 2)
av0, ap0, _ = aux.cf_heads(tok, act, same, 3, 10.0)
assert float(av0.abs().max()) < 1e-6 and float(ap0.abs().max()) < 1e-6          # other actions = the action: advantage 0
with torch.no_grad():                           # a head that says "no progress if the turn action is positive"
    for n in aux.prog.net:
        for m in n:
            if hasattr(m, "weight"):
                m.weight.zero_(); m.bias.zero_()
    for i in range(2):
        aux.prog.act[i].weight.zero_(); aux.prog.act[i].bias.zero_(); aux.prog.act[i].weight[0, 0] = 1.0
        aux.prog.net[i][0].weight[0, 2 * 128] = 1.0
        aux.prog.net[i][2].weight[0, 0] = 1.0
        aux.prog.net[i][4].weight[0, 0] = 5.0
a_pos, a_neg = torch.zeros(B, N, 2), torch.zeros(B, N, 2); a_pos[..., 0], a_neg[..., 0] = 1.0, -1.0
_, ap1, _ = aux.cf_heads(tok, a_pos, a_neg.unsqueeze(0), 3, 10.0)
_, ap2, _ = aux.cf_heads(tok, a_neg, a_pos.unsqueeze(0), 3, 10.0)
assert float(ap1.min()) > 0.0 and float(ap2.max()) < 0.0 and torch.allclose(ap1, -ap2)
aux_v = AuxWM(pol.encoder, (1,), feat=False, viol=(1, 3))
assert aux_v.cf_heads(tok, act, alt)[1] is None and aux_v.state_dict().keys() == {k for k in aux_v.state_dict() if not k.startswith("prog.")}
print("3. what-if cost: 0 for equal actions, sign follows the head, None without the head")
print("ALL TESTS PASSED")
