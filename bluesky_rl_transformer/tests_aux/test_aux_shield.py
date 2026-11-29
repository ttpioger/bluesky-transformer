"""Unit tests of rl_tf/aux_shield.py (CPU, seconds). Run from bluesky_rl_transformer/: python -m tests_aux.test_aux_shield"""
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from rl_tf.aux_wm import AuxWM, ac_rows
from rl_tf.aux_shield import LearnedShieldFn, load_aux
from rl_tf.networks import build_policy
from rl_tf.envs import obs_dims
from rl_tf.lidar import AC_FEATURES, Lidar, token_cfg

torch.manual_seed(0)
np.random.seed(0)
lid = dict(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, ac_tokens=10, zone_tokens=5,
           act_tokens=4, edge_tokens=8, ac_cpa=1, map_px=0, map_range_km=150.0, route_token=0)
dims = obs_dims(lid, 4)
args = dict(patch=4, d_model=128, n_heads=4, n_layers=3, features_dim=256, log_std_init=0.0, fourier=4, cls_token=1)
pol = build_policy(dims, args).eval()
enc = pol.encoder
N, K, S = 5, enc.k, dims["state_dim"]
state = torch.randn(N, S) * 0.3
lidar = torch.rand(N, dims["lidar_ch"], dims["n_rays"])
o = S - enc.extra
blk = slice(o, o + K * enc.ac_f)
rows = state[:, blk].reshape(N, K, enc.ac_f)
rows[..., AC_FEATURES] = 0.1                 # CPA time: soon
rows[..., AC_FEATURES + 1] = 0.05            # CPA distance: small (risk > 0)
state[:, blk] = rows.reshape(N, -1)
state[:, o + K * enc.ac_f:o + K * enc.ac_f + K] = 1.0                       # all rows real
state[:, o + K * enc.ac_f + K:] = state[:, o + K * enc.ac_f + K:].abs().clamp(max=1.0)
built = {f"A{i}": (state[i].numpy(), lidar[i].numpy()) for i in range(N)}
with torch.no_grad():
    a0 = pol.forward_feats(state[None], lidar[None])[0].mean.clamp(-1, 1)[0].numpy()

# 1. predictor at zero (start of the training): the prediction does not depend on the action -> no change
aux = AuxWM(enc, (1, 3), feat=True).eval()
fn = LearnedShieldFn(pol, aux, horizon=1)
out = fn(None, built)
got = np.stack([out[a] for a in built])
assert np.allclose(got, a0, atol=1e-6), np.abs(got - a0).max()
st = fn.stats()
assert st["ls_decisions"] == N and st["ls_changed"] == 0 and st["ls_over_threshold"] == N, st
assert st["ls_risk_policy"] > 0.0
print("1. zero predictor: action = policy action, predicted risk", round(st["ls_risk_policy"], 4))

# 2. hand-made predictor: CPA distance grows with the heading action -> the filter turns to the positive side
def fake(i, h_row, h_cls, actions):
    d = torch.zeros(*h_row.shape[:-1], enc.ac_f)
    d[..., AC_FEATURES + 1] = 0.05 * actions[..., :1]                      # first action of the k, heading part
    return d
aux.feat.forward = fake
fn = LearnedShieldFn(pol, aux, horizon=1, min_gain=0.0)
out = fn(None, built)
got = np.stack([out[a] for a in built])
want = np.clip(a0[:, 0] + 1.0, -1, 1)
assert np.allclose(got[:, 0], want, atol=1e-6), (got[:, 0], want)
assert np.allclose(got[:, 1], a0[:, 1], atol=1e-6)                         # speed action of the policy
st = fn.stats()
assert st["ls_changed"] == int((a0[:, 0] < 1.0).sum()) and st["ls_risk_chosen"] < st["ls_risk_policy"], st
print("2. hand-made predictor: heading action", a0[:, 0].round(2), "->", got[:, 0].round(2),
      "| predicted risk", round(st["ls_risk_policy"], 4), "->", round(st["ls_risk_chosen"], 4))

# 3. a large turn cost keeps the policy action; threshold above the risk keeps it too
for kw in (dict(turn_cost=10.0), dict(threshold=2.0)):
    fn = LearnedShieldFn(pol, aux, horizon=1, **kw)
    got = np.stack([fn(None, built)[a] for a in built])
    assert np.allclose(got, a0, atol=1e-6) and fn.stats()["ls_changed"] == 0, kw
print("3. turn cost 10 and threshold 2: no change")

# 4. horizon 3 uses the predictor of horizon 3 (the action is held: k * A values); a horizon that was not trained fails
seen = []
def fake3(i, h_row, h_cls, actions):
    seen.append((i, actions.shape[-1]))
    return torch.zeros(*h_row.shape[:-1], enc.ac_f)
aux.feat.forward = fake3
LearnedShieldFn(pol, aux, horizon=3)(None, built)
assert set(seen) == {(1, 6)}, set(seen)
try:
    LearnedShieldFn(pol, aux, horizon=2)
    raise SystemExit("horizon 2 must fail")
except ValueError as e:
    print("4. horizon 3 ok; horizon 2:", e)

# 5. load_aux reads the predictor from a policy file as scripts.train writes it
del aux.feat.forward
c = {**args, **lid, "history": 4}
with tempfile.TemporaryDirectory() as td:
    f = Path(td) / "m.pt"
    torch.save({"args": c, "dims": dims, "policy": pol.state_dict(), "aux_wm": aux.state_dict(), "aux_horizons": [1, 3]}, f)
    aux2 = load_aux(f, pol, Lidar(n_rays=120, fov_deg=360.0, max_range_km=50.0, zone_flag=True, speed=True, **token_cfg(c)))
    assert aux2.horizons == (1, 3) and abs(aux2.reach_km - (50.0 + 5 * 1.852)) < 1e-6, (aux2.horizons, aux2.reach_km)
    torch.save({"args": c, "dims": dims, "policy": pol.state_dict()}, f)
    try:
        load_aux(f, pol, None)
        raise SystemExit("a file with no predictor must fail")
    except ValueError as e:
        print("5. load ok; file with no predictor:", str(e)[-60:])
print("ALL TESTS PASSED")
