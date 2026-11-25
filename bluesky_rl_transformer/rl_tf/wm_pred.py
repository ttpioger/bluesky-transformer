"""Learned traffic predictor for the shield (Hail Mary, 2026-11-25; handoff MA item 5).

Gate experiment (claude_tools/hm_wm_train.py, seeds 13 -> 17, 512 true counterfactual branches): a factual predictor
mu(z) of the position of another controlled aircraft has about half the error of the straight line at 10-30 s, and the
commanded-heading track (intent sharing) is worse than the straight line, because the commands change at each
decision. The command of the own aircraft adds no information (the others react very little within 30 s), so the
features here do not use it: one predicted track per other aircraft, the same for every candidate heading.

mu predicts the displacement of aircraft j in its body frame (forward, right; km) at 10, 20, ..., 10 x H seconds, as a
correction to the straight line. Features: speed, remaining commanded turn, last turn, reference bearing, goal, the
own aircraft relative to j, the nearest third aircraft. Training: claude_tools/hm_wm_train2.py (squared loss).
"""
from __future__ import annotations
import numpy as np

N_FEAT = 17


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def body(dx, dy, hdg):
    """World offsets (east, north; any unit) -> body frame of heading hdg (forward, right)."""
    h = np.deg2rad(hdg)
    return dx * np.sin(h) + dy * np.cos(h), dx * np.cos(h) - dy * np.sin(h)


def features(xy, hdg, gs, alive, hdg_prev, tgt, qdr, decided, goals, j, i):
    """z [N_FEAT] for the other aircraft j as the aircraft i sees it.
    xy [N, 2] km (east, north), hdg [N] deg, gs [N] m/s, alive [N] bool, hdg_prev [N] heading at the previous decision,
    tgt [N] latest commanded heading, qdr [N] latest reference bearing (nan = none), decided [N] 1 if that command
    is of this decision, goals [N, 2] km."""
    z = np.zeros(N_FEAT, dtype=np.float32)
    xj, yj, hj, gj = xy[j, 0], xy[j, 1], hdg[j], gs[j]
    z[0] = gj / 150.0
    z[1] = np.clip(wrap(tgt[j] - hj) / 90.0, -2.0, 2.0) if np.isfinite(tgt[j]) else 0.0
    z[2] = wrap(hj - hdg_prev[j]) / 20.0 if np.isfinite(hdg_prev[j]) else 0.0
    r = np.deg2rad(wrap(qdr[j] - hj)) if np.isfinite(qdr[j]) else 0.0
    z[3], z[4] = np.sin(r), np.cos(r)
    gf, gr = body(goals[j, 0] - xj, goals[j, 1] - yj, hj)
    gd = float(np.hypot(gf, gr))
    z[5], z[6], z[7] = gd / 100.0, gr / max(gd, 1e-6), gf / max(gd, 1e-6)
    ef, er = body(xy[i, 0] - xj, xy[i, 1] - yj, hj)
    z[8], z[9] = ef / 50.0, er / 50.0
    hi, hjr = np.deg2rad(hdg[i]), np.deg2rad(hj)
    vf, vr = body(gs[i] * np.sin(hi) - gj * np.sin(hjr), gs[i] * np.cos(hi) - gj * np.cos(hjr), hj)
    z[10], z[11] = vf / 300.0, vr / 300.0
    z[12] = float(decided[j])
    d = np.hypot(xy[:, 0] - xj, xy[:, 1] - yj)
    d[[j, i]] = np.inf
    d[~np.asarray(alive, dtype=bool)] = np.inf
    k = int(np.argmin(d))
    if np.isfinite(d[k]) and d[k] < 60.0:
        kf, kr = body(xy[k, 0] - xj, xy[k, 1] - yj, hj)
        hk = np.deg2rad(hdg[k])
        wf, wr = body(gs[k] * np.sin(hk) - gj * np.sin(hjr), gs[k] * np.cos(hk) - gj * np.cos(hjr), hj)
        z[13:17] = (kf / 50.0, kr / 50.0, wf / 300.0, wr / 300.0)
    return z


class Predictor:
    """mu from a file of claude_tools/hm_wm_train2.py: dict(net=state dict, mu, sd, H, hidden)."""

    def __init__(self, path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.H = int(ck["H"])
        h = int(ck.get("hidden", 256))
        self.net = torch.nn.Sequential(torch.nn.Linear(N_FEAT, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(),
                                       torch.nn.Linear(h, 2 * self.H))
        self.net.load_state_dict(ck["net"])
        self.net.eval()
        self.mu, self.sd = np.asarray(ck["mu"], dtype=np.float64), np.asarray(ck["sd"], dtype=np.float64)
        self._torch = torch

    def displacement(self, Z, gs):
        """Z [M, N_FEAT], gs [M] m/s -> displacement [M, H, 2] (forward, right; km) at 10, 20, ... s."""
        with self._torch.no_grad():
            r = self.net(self._torch.as_tensor(np.asarray(Z, dtype=np.float32))).numpy() * self.sd + self.mu
        r = r.reshape(len(Z), self.H, 2)
        r[:, :, 0] += np.asarray(gs, dtype=np.float64)[:, None] * 10.0 * np.arange(1, self.H + 1)[None, :] / 1000.0
        return r
