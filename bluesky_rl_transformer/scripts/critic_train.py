"""Data collection and training of the learned safety critic (rl_tf/safety_critic.py), 2026-11-24.

collect: fly the model with the shield and exploration (--mask-explore P: when the request is blocked, the mask picks
  a random allowed heading with probability P) and the critic log on. At every mask decision with traffic, the
  features of the executed heading are kept; label = a new loss of separation (start conflicts excluded), area entry
  or sector exit of that aircraft within the next --horizon decisions. Stream seeds --data-seeds (never 7 / 11 / 13 /
  17 / 42). Output OUT/data_*.npz.
train: MLP 8 -> 32 -> 32 -> 1 on the collected data (binary cross-entropy, positive weight = negatives / positives),
  5 % held out; prints the AUC (all decisions and blocked-request decisions). Output OUT/critic.pt.

Usage (from bluesky_rl_transformer/):
  python -m scripts.critic_train collect --env ma --model M.pt --episodes 200 --data-seeds 29 --procs 30 --out DIR \\
      [mask flags]
  python -m scripts.critic_train train --out DIR
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
from rl_tf.heading_mask import add_mask_args, mask_overrides

FORBIDDEN = (7, 11, 13, 17, 42)


def _collect(job):
    from scripts.competition_eval import _load_member, N_AGENTS_MA
    from rl_tf.envs import FlightEnv, rollout_episode, v2_kwargs
    from rl_tf.common import setup_torch
    model, kind, a, b, seed, mask, horizon, out = job
    setup_torch(a)
    policy, fn, rew, lidar, history, c = _load_member(model, "cpu")
    v2 = v2_kwargs({**c, **mask})
    F, Y, P = [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        env = FlightEnv("single" if kind == "sa" else "multi", N_AGENTS_MA, env_kw={}, v2=v2, **rew)
        orig_step = env.step
        cum = {}

        def step(acts):
            env._cur_step = step.k
            o, r, te, tr, inf = orig_step(acts)
            for ag, i in inf.items():
                n = float(i.get("intrusion_events_no_start", i.get("intrusion_events", 0))) \
                    + float(i.get("restricted_area_events", 0)) + float(i.get("sector_exit_events", 0))
                cum.setdefault(ag, {})[step.k] = n
            step.k += 1
            return o, r, te, tr, inf
        env.step = step
        for i in range(a):
            env.env.reset(seed=seed if i == 0 else None)
        for i in range(a, b):
            step.k = 0
            cum.clear()
            env._critic_log = []
            rollout_episode(env, fn, seed if i == 0 else None, lidar, history, max_steps=400)
            for ag, t, f, proj in env._critic_log:
                ct = cum.get(ag, {})
                before = ct.get(t - 1, 0.0)
                later = [ct[k] for k in range(t, t + horizon) if k in ct]
                after = later[-1] if later else before
                F.append(f), Y.append(float(after > before)), P.append(float(proj))
        env.close()
    np.savez_compressed(out, F=np.asarray(F, dtype=np.float32), y=np.asarray(Y, dtype=np.float32),
                        proj=np.asarray(P, dtype=np.float32))
    return out, len(Y), float(np.mean(Y)) if Y else 0.0


def auc(score, y):
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    npos, nneg = y.sum(), len(y) - y.sum()
    return float((r[y > 0.5].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect", "train"])
    p.add_argument("--env", choices=["sa", "ma"], default="ma")
    p.add_argument("--model")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--data-seeds", type=int, nargs="+", default=[29])
    p.add_argument("--horizon", type=int, default=18, help="label window in decisions (default 18 = 3 min)")
    p.add_argument("--procs", type=int, default=30)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--alpha", type=float, default=0.2, help="weight of |candidate - request| / 180 at use time")
    p.add_argument("--out", required=True)
    add_mask_args(p, from_checkpoint=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "collect":
        for s in a.data_seeds:
            if s in FORBIDDEN:
                raise SystemExit(f"data seed {s} is reserved")
        mask = mask_overrides(a)
        jobs = []
        per = max(1, a.procs // len(a.data_seeds))
        for s in a.data_seeds:
            edges = np.linspace(0, a.episodes, per + 1).astype(int)
            jobs += [(a.model, a.env, int(edges[i]), int(edges[i + 1]), s, mask, a.horizon,
                      str(out / f"data_{a.env}_s{s}_{i:03d}.npz")) for i in range(per)]
        t0 = time.time()
        with mp.get_context("spawn").Pool(min(a.procs, len(jobs)), maxtasksperchild=1) as pool:
            res = pool.map(_collect, jobs)
        n = sum(r[1] for r in res)
        print(f"collected {n} decisions, positive share {np.average([r[2] for r in res], weights=[max(r[1],1) for r in res]):.3f} "
              f"in {time.time() - t0:.0f} s", flush=True)
        return
    import torch
    d = [np.load(f) for f in sorted(out.glob("data_*.npz"))]
    F = np.concatenate([x["F"] for x in d]).astype(np.float64)
    y = np.concatenate([x["y"] for x in d]).astype(np.float64)
    pr = np.concatenate([x["proj"] for x in d]) > 0.5
    mu, sd = F.mean(0), F.std(0) + 1e-6
    X = torch.tensor((F - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(y, dtype=torch.float32)
    g = torch.Generator().manual_seed(5)
    perm = torch.randperm(len(y), generator=g)
    nv = max(1, len(y) // 20)
    va, tr = perm[:nv], perm[nv:]
    torch.manual_seed(5)
    net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
                              torch.nn.Tanh(), torch.nn.Linear(32, 1))
    pos_w = torch.tensor((1 - y[tr.numpy()].mean()) / max(y[tr.numpy()].mean(), 1e-6))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for ep in range(a.epochs):
        o = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(o), 2048):
            idx = o[i:i + 2048]
            loss = lossf(net(X[idx])[:, 0], Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sv = net(X[va])[:, 0].numpy()
    yv, pv = y[va.numpy()], pr[va.numpy()]
    msg = f"data {len(y)} decisions (positive {y.mean():.3f}, blocked {pr.mean():.3f}); held-out AUC all {auc(sv, yv):.3f}"
    if pv.sum() > 10 and 0 < yv[pv].sum() < pv.sum():
        msg += f", blocked-request decisions {auc(sv[pv], yv[pv]):.3f} (n {int(pv.sum())})"
    print(msg, flush=True)
    sdict = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    torch.save(dict(w0=sdict["0.weight"], b0=sdict["0.bias"], w1=sdict["2.weight"], b1=sdict["2.bias"],
                    w2=sdict["4.weight"], b2=sdict["4.bias"], mu=mu, sd=sd, alpha=a.alpha, horizon=a.horizon,
                    n=len(y), note=msg), out / "critic.pt")
    json.dump(dict(note=msg), open(out / "critic_log.json", "w"))
    print(f"-> {out / 'critic.pt'}", flush=True)


if __name__ == "__main__":
    main()
