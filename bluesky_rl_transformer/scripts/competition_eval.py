"""Competition protocol, multi agent: the first 1000 episodes of seed 42 (repo root scripts/evaluate_competition.py).

Protocol of the official script: one environment, reset(seed=42) for episode 0, then reset() with no seed, so the
scenario sequence continues from the same random stream. The scenario of episode i does not depend on the actions
(test: scripts.competition_eval --self-check). So a worker process gets the episodes [a, b): it does `a` resets with
no flight to move the stream forward, then it flies its episodes. The result is the same as one process.

Output: results/NAME_competition_ma.json (mean, std, one row per flight) and a table
metric | fly straight | our model, printed and sent to W&B (key competition/summary).
The fly-straight values depend only on the episode count and the seed. They are kept in
results/competition_straight_ma_N_seedS.json and read from there by later runs.

Shield flags (--heading-mask, --mask-*): see rl_tf/heading_mask.py. The defaults are the values of the final set
GRAB_s10p6_k15, so the final run needs no shield flag. The shield values saved in the model file are not used.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
from rl_tf.envs import FlightEnv, REWARD_DEFAULTS, METRIC_KEYS, rollout_episode, v2_kwargs
from rl_tf.lidar import Lidar, token_cfg
from rl_tf.common import setup_torch, write_json, wandb_init, add_wandb_args, summary_table, SUMMARY_ROWS
from rl_tf.heading_mask import add_mask_args, mask_values, mask_settings

SEED, N_EPISODES, N_AGENTS = 42, 1000, 10                # official values
MAX_STEPS = 400                                          # decisions per episode (3000 s limit at 10 s per decision)


def _job(job):
    """Worker: the episodes [a, b) of the stream of `seed`, with the model (or the zero action if model is None)."""
    import contextlib
    import io
    model, a, b, seed, device, mask = job
    setup_torch(0)
    rew, lidar, history, v2 = dict(REWARD_DEFAULTS), Lidar(), 1, None
    if model is None:
        fn = lambda raw, built: {k: np.zeros(2, dtype=np.float32) for k in raw}
    else:
        policy, fn, rew, lidar, history, c = _load_member(model, device)
        v2 = v2_kwargs({**c, **mask})                        # action mapping of the model file; shield of the flags
    with contextlib.redirect_stdout(io.StringIO()):
        env = FlightEnv(N_AGENTS, v2=v2, **rew)
        env.extra_info = True                                # start geometry in the rows, not scored
        for i in range(a):                                   # move the random stream to episode a, no flight
            env.env.reset(seed=seed if i == 0 else None)
        rows = []
        for i in range(a, b):
            ep = rollout_episode(env, fn, seed if i == 0 else None, lidar, history, max_steps=MAX_STEPS)
            rows += [{"episode_index": i, "aircraft": ac, **r} for ac, r in ep.items()]
        env.close()
    return rows


def _load_member(model, device):
    """A saved policy and its settings: (policy, deterministic policy_fn, reward weights, Lidar, history, args)."""
    from rl_tf.networks import load_policy
    from rl_tf.common import policy_fn_from
    policy, ck = load_policy(model, device)
    c = ck["args"]
    rew = {**REWARD_DEFAULTS, "goal_distance_penalty": 0.0, **{k: c[k] for k in REWARD_DEFAULTS if k in c}}
    lidar = Lidar(n_rays=c["n_rays"], fov_deg=c["fov_deg"], max_range_km=c["max_range_km"],
                  zone_flag=bool(c.get("zone_flag", 0)), speed=bool(c.get("lidar_speed", 0)), **token_cfg(c))
    return policy, policy_fn_from(policy, device, deterministic=True), rew, lidar, c["history"], c


def run(model, episodes, seed, workers, device="cpu", mask=None):
    """All flights of the protocol, in episode order. One row per flight (per aircraft and episode).
    mask: the shield settings (rl_tf.heading_mask.mask_values); not used with model None (fly straight)."""
    w = max(1, min(workers, episodes))
    edges = np.linspace(0, episodes, w + 1).astype(int)
    jobs = [(model, int(edges[i]), int(edges[i + 1]), seed, device, mask) for i in range(w)]
    if w == 1:
        parts = [_job(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(w) as pool:
            parts = pool.map(_job, jobs)
    return [r for p in parts for r in p]


def stats(rows):
    keys = METRIC_KEYS + ["ep_return"]
    return ({k: float(np.mean([r[k] for r in rows])) for k in keys}, {k: float(np.std([r[k] for r in rows])) for k in keys})


def mask_stats(rows):
    """Heading mask over all flights (rows with the mask keys): decisions, projected share, mean angle, fallbacks."""
    rows = [r for r in rows if "mask_decisions" in r]
    if not rows:
        return None
    dec, proj = sum(r["mask_decisions"] for r in rows), sum(r["mask_projected"] for r in rows)
    ang = sum(r["mask_mean_angle_deg"] * r["mask_projected"] for r in rows)
    return {"decisions": int(dec), "projected": int(proj), "projected_share": proj / max(dec, 1),
            "mean_projection_deg": ang / max(proj, 1), "fallbacks": int(sum(r["mask_fallbacks"] for r in rows)),
            "fallbacks_per_flight": float(np.mean([r["mask_fallbacks"] for r in rows]))}


def self_check(episodes, workers):
    """The fly-straight metrics of this script (several workers) against the official loop (one process)."""
    import contextlib
    import io
    ours = run(None, episodes, SEED, workers)
    with contextlib.redirect_stdout(io.StringIO()):
        env = FlightEnv(N_AGENTS).env                        # the bare competition environment
        ref = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=SEED if ep == 0 else None)
            while env.agents:
                obs, _, te, tr, infos = env.step({a: np.zeros(2, dtype=np.float32) for a in env.agents})
                ref += [(ep, a, infos[a]) for a in infos if te[a] or tr[a]]
        env.close()
    # compare flight by flight (episode, aircraft): aircraft that end at the same step can be listed in another order
    a = {(r["episode_index"], r["aircraft"]): [float(r[k]) for k in METRIC_KEYS] for r in ours}
    b = {(ep, ac): [float(info[k]) for k in METRIC_KEYS] for ep, ac, info in ref}
    same = len(ours) == len(ref) and a == b
    print(f"self-check, {episodes} episodes, {workers} workers: {len(ours)} flights against {len(ref)} official flights; "
          f"all 8 metrics of all flights equal: {same}")
    return same


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/sa_route_ft_final.pt", help="Policy file. Default: the final model.")
    p.add_argument("--env", choices=["ma"], default="ma", help="This branch holds the multi-agent evaluation only.")
    p.add_argument("--episodes", type=int, default=N_EPISODES, help=f"Official: {N_EPISODES}.")
    p.add_argument("--seed", type=int, default=SEED, help=f"Official: {SEED}.")
    p.add_argument("--workers", type=int, default=6, help="Processes. Each one uses one thread.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--name", default=None, help="Name of the result file. Default: the model file name.")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--self-check", action="store_true", help="Compare fly straight with the official loop, then stop.")
    add_mask_args(p)
    add_wandb_args(p)
    args = p.parse_args(argv)
    if args.self_check:
        raise SystemExit(0 if self_check(args.episodes, args.workers) else 1)
    mask = mask_values(args)
    import torch
    c = torch.load(args.model, map_location="cpu", weights_only=False)
    name, out = args.name or Path(args.model).stem, Path(args.out_dir)
    official = args.episodes == N_EPISODES and args.seed == SEED
    if not official:
        print(f"NOTE: {args.episodes} episodes of seed {args.seed}; the official protocol is {N_EPISODES} episodes of seed {SEED}.")

    t0 = time.time()
    cache = out / "results" / f"competition_straight_ma_{args.episodes}_seed{args.seed}.json"
    if cache.exists():
        straight = json.loads(cache.read_text())
        print(f"Read {cache}")
    else:
        s_rows = run(None, args.episodes, args.seed, args.workers)
        s_mean, s_std = stats(s_rows)
        straight = {"policy": "fly straight (zero action)", "kind": "ma", "episodes": args.episodes, "seed": args.seed,
                    "n_flights": len(s_rows), "mean": s_mean, "std": s_std,
                    "note": "ep_return uses the default reward weights of this folder"}
        write_json(cache, straight)
    rows = run(args.model, args.episodes, args.seed, args.workers, args.device, mask)
    mean, std = stats(rows)
    wall = time.time() - t0
    print(f"\n{name}: competition protocol ma, {args.episodes} episodes of seed {args.seed}, {len(rows)} agent episodes, "
          f"{'OFFICIAL count' if official else 'NOT the official count'}, {wall:.0f} s")
    wb = wandb_init(args.wandb, args.wandb_project, name)
    cols, table = summary_table(straight["mean"], mean, c["args"].get("seed", "?"), wb, key="competition/summary")
    print("std over the flights: " + ", ".join(f"{label} {std[k]:.2f}" for k, label in SUMMARY_ROWS if k in std))
    hm = mask_settings(v2_kwargs({**c["args"], **mask}))
    ms = mask_stats(rows)
    if ms:
        print(f"heading mask {hm}: projected {ms['projected']} of {ms['decisions']} decisions "
              f"({100 * ms['projected_share']:.1f} %), mean projection {ms['mean_projection_deg']:.1f} deg, "
              f"all-blocked fallbacks {ms['fallbacks']}")
    write_json(out / "results" / f"{name}_competition_ma.json", {
        "status": "EXPLORATORY", "name": name, "model": args.model, "kind": "ma", "episodes": args.episodes,
        "seed": args.seed, "official_protocol": official, "n_flights": len(rows), "n_params": c["n_params"],
        "deterministic": True, "mean": mean, "std": std, "std_note": "population std over the flights (one model seed)",
        "fly_straight": {k: straight[k] for k in ["mean", "std", "n_flights"] if k in straight},
        "table": {"columns": cols, "rows": table}, "wall_seconds": wall, "heading_mask": hm, "mask_stats": ms,
        "rows": rows})
    if wb is not None:
        wb.summary.update({f"competition/{k}_{s}": v for s, d in [("mean", mean), ("std", std)] for k, v in d.items()})
        wb.summary.update({"competition/episodes": args.episodes, "competition/seed": args.seed})
        wb.finish()


if __name__ == "__main__":
    main()
