"""Learned safety critic for the heading mask (2026-11-24, user OK "try this one also").

Idea (Recovery RL, Thananjeyan et al. 2021: a learned safety critic): a small network predicts, for a candidate
heading, the probability of a new loss of separation, area entry or sector exit within the next few minutes. The
mask's hard rules stay: blocked headings stay blocked. The critic only RANKS the headings that the mask allows, when the
policy's request is blocked (before: the free heading nearest to the request). So safety never depends on the critic.

Features of a candidate (all from the mask geometry, own frame):
  0 offset / G                      (candidate relative to the reference bearing)
  1 turn needed / 180               (candidate heading minus current heading)
  2 free path / (3 * block distance) (distance to the first area / sector-edge point on the predicted path, capped)
  3 min separation 120 s / sep_km   (capped at 3)
  4 min separation 300 s / sep_km   (capped at 3)
  5 aircraft within 30 km / 10
  6 goal distance / 100 km           (capped at 2)
  7 |candidate - request| / 180
The network: 8 -> 32 -> 32 -> 1 (tanh, sigmoid), trained by scripts/critic_train.py; forward in numpy here.
"""
from __future__ import annotations
import numpy as np
from .heading_mask import free_path, min_separation, ARC_FALLBACK_FACTOR

N_FEAT = 8
HORIZON_LONG_S = 300.0


def _wrap(x):
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def cand_features(geo, goal_rel_deg, cand_off, req_off, G, dist_km, goal_km, speed_ms, turn_rate_dps, intr):
    """Features [C, N_FEAT] for the candidate offsets cand_off [C] (degrees, relative to the reference bearing)."""
    cand = np.atleast_1d(np.asarray(cand_off, dtype=np.float64))
    if geo is None:
        geo = ([], None)
    dkm = min(float(dist_km), float(goal_km))
    L = ARC_FALLBACK_FACTOR * max(float(dist_km), 1e-6)
    tgt = goal_rel_deg + cand
    fp = free_path(geo, tgt, speed_ms, turn_rate_dps, L)
    F = np.zeros((len(cand), N_FEAT))
    F[:, 0] = cand / float(G)
    F[:, 1] = _wrap(tgt) / 180.0
    F[:, 2] = np.minimum(fp, L) / L
    if intr is not None and len(np.asarray(intr["pos"]).reshape(-1, 2)):
        sep = float(intr["sep_km"])
        s1 = min_separation(tgt, speed_ms, turn_rate_dps, intr)
        s2 = min_separation(tgt, speed_ms, turn_rate_dps, dict(intr, horizon_s=HORIZON_LONG_S))
        F[:, 3] = np.minimum(s1 / sep, 3.0)
        F[:, 4] = np.minimum(s2 / sep, 3.0)
        pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
        F[:, 5] = float((np.hypot(pos[:, 0], pos[:, 1]) <= 30.0).sum()) / 10.0
    else:
        F[:, 3] = 3.0
        F[:, 4] = 3.0
    F[:, 6] = min(float(goal_km) / 100.0, 2.0)
    F[:, 7] = np.abs(_wrap(cand - req_off)) / 180.0
    return F


class Critic:
    """numpy forward of the trained critic (file from scripts/critic_train.py)."""

    def __init__(self, path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.w = [np.asarray(ck[k], dtype=np.float64) for k in ("w0", "b0", "w1", "b1", "w2", "b2")]
        self.mu = np.asarray(ck["mu"], dtype=np.float64)
        self.sd = np.asarray(ck["sd"], dtype=np.float64)
        self.alpha = float(ck.get("alpha", 0.2))

    def risk(self, F):
        x = (np.asarray(F, dtype=np.float64) - self.mu) / self.sd
        w0, b0, w1, b1, w2, b2 = self.w
        h = np.tanh(x @ w0.T + b0)
        h = np.tanh(h @ w1.T + b1)
        z = (h @ w2.T + b2)[:, 0]
        return 1.0 / (1.0 + np.exp(-z))
