"""Extra report videos (2026-11-30, user request; GIF because no MP4 encoder is installed). Read only: flights do not change.

Modes (run with the code snapshot as cwd and PYTHONPATH=$W:$W/..; mask flags as in competition_eval):
  sa_route   SA, one seed per GIF: map with the flown track, the cheapest route from the start and from the current
             position, plus two panels against the decision step (10 s): cheapest remaining route length [km] and
             distance to the nearest other aircraft [NM] (line at 5 NM = loss of separation).
             "Cheapest route" = rl_tf/route.py route_plan (visibility graph + Dijkstra) around the real areas grown by
             --buffer-nm, from the aircraft position to the goal. This is a display route with one fixed margin; the
             shield's own route options (margin, /2, /4, budget) can differ.
             --pick N: fly seeds of --seeds, keep the N seeds with the largest detour of the start route (no video for
             the others).
  ma_grid    MA, one GIF with one small panel per seed (--seeds, e.g. 300..349): tracks, aircraft (red during a loss
             of separation or inside an area), goals (green when reached); panel title = seed and clean flights.
  ma_traffic MA, one GIF per seed: same seed and flags, one panel per aircraft count of --n-agents (e.g. 10 20).
             Note: the scenario generator draws a new layout for each aircraft count.
Flights run in a process pool (--workers, one thread each).
"""
from __future__ import annotations
import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402
from PIL import Image                                            # noqa: E402

sys.path.insert(0, "/tudelft.net/staff-umbrella/rlml/tpioger/claude_tools")
import record_final as RF                                        # noqa: E402
from rl_tf.heading_mask import add_mask_args, mask_overrides     # noqa: E402

NM2KM = 1.852


def _clean(r):
    return r["waypoint_reached"] >= 1 and r["intrusion_events"] == 0 and r["restricted_area_events"] == 0 \
        and r["sector_exit_events"] == 0


def _compact(scen, frames, rows, ids):
    """Picklable flight: map geometry, per-frame positions, running events, scores."""
    c = scen.center
    sec = np.asarray(scen.sector)
    areas = [np.stack(RF._xy(np.asarray(o.vertices)[:, 0], np.asarray(o.vertices)[:, 1], c), axis=1)
             for o in scen.obstacles]
    agent_of = {ac: a for a, ac in ids.items()}
    goals = []
    for s in scen.agents:
        a = agent_of.get(s.ac_id)
        goals.append((np.array(RF._xy(s.goal[0], s.goal[1], c)), s.ac_id,
                      bool(a in rows and rows[a]["waypoint_reached"] >= 1)))
    pos = [{i: np.array(RF._xy(la, lo, c)) for i, la, lo, _ in f["ac"]} for f in frames]
    ev = RF._events(frames, scen, ids)
    return dict(sector=np.stack(RF._xy(sec[:, 0], sec[:, 1], c), axis=1), areas=areas, goals=goals, pos=pos,
                t=[f["t"] for f in frames], ev=[(e[0], e[1], set(e[2]), set(e[3])) for e in ev],
                ctrl=set(ids.values()), clean=sum(_clean(r) for r in rows.values()), n=len(rows),
                goal=sum(r["waypoint_reached"] >= 1 for r in rows.values()),
                intr=float(sum(r["intrusion_events"] for r in rows.values())),
                area=float(sum(r["restricted_area_events"] for r in rows.values())))


def _fly_job(job):
    model, kind, seed, mask, n_agents = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    return seed, n_agents, _compact(*RF.fly(model, kind, seed, mask, n_agents=n_agents))


def _pool(jobs, workers):
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as p:
        return p.map(_fly_job, jobs, chunksize=1)


# ---------------------------------------------------------------- SA: route + time panels
def _plan(fl, k, buffer_km):
    from rl_tf import route as R
    own = [i for i in fl["ctrl"] if i in fl["pos"][k]]
    if not own:
        return None, None
    p = fl["pos"][k][own[0]]
    g = fl["goals"][0][0]
    R.route_plan([a - p for a in fl["areas"]], g - p, buffer_km, sector=fl["sector"] - p)
    path = np.asarray(R.LAST_PATH[0], float) + p
    return path, float(np.sum(np.hypot(*np.diff(path, axis=0).T)))


def _sa_series(fl, buffer_km):
    own = next(iter(fl["ctrl"]))
    routes, cost, near = [], [], []
    for k in range(len(fl["pos"])):
        path, L = _plan(fl, k, buffer_km)
        routes.append(path)
        cost.append(np.nan if L is None else L)
        P = fl["pos"][k]
        d = [np.hypot(*(P[own] - q)) / NM2KM for i, q in P.items() if i != own] if own in P else []
        near.append(min(d) if d else np.nan)
    return routes, np.array(cost), np.array(near)


def sa_route(args, mask):
    flights = _pool([(args.model, "sa", s, mask, 10) for s in args.seeds], args.workers)
    bkm = args.buffer_nm * NM2KM
    data = []
    for seed, _, fl in flights:
        routes, cost, near = _sa_series(fl, bkm)
        straight = float(np.hypot(*(fl["goals"][0][0] - fl["pos"][0][next(iter(fl["ctrl"]))])))
        data.append((cost[0] - straight, seed, fl, routes, cost, near))
        print(f"seed {seed}: clean {fl['clean']}/{fl['n']} goal {fl['goal']} intr {fl['intr']:g} area {fl['area']:g} "
              f"start route {cost[0]:.1f} km (straight {straight:.1f}, detour {cost[0] - straight:.1f}) "
              f"min nearest {np.nanmin(near):.1f} NM", flush=True)
    if args.pick:
        data = sorted(data, key=lambda x: -x[0])[: args.pick]
        print("picked (largest detour of the start route):", [d[1] for d in data], flush=True)
    for _, seed, fl, routes, cost, near in data:
        _sa_video(args, seed, fl, routes, cost, near)


def _sa_video(args, seed, fl, routes, cost, near):
    from rl_tf.lidar import inflate_polygon
    bkm = args.buffer_nm * NM2KM
    own = next(iter(fl["ctrl"]))
    n = len(fl["pos"])
    sec = fl["sector"]
    fig = plt.figure(figsize=(7.0, 9.6), dpi=args.dpi)
    axm = fig.add_axes([0.03, 0.37, 0.94, 0.58])
    axc = fig.add_axes([0.13, 0.20, 0.83, 0.13])
    axn = fig.add_axes([0.13, 0.04, 0.83, 0.13], sharex=axc)
    steps = np.arange(n)

    def frame(k, final=False):
        axm.clear()
        axm.fill(*np.r_[sec, sec[:1]].T, facecolor="none", edgecolor="#2ca02c", lw=1.5)
        for a in fl["areas"]:
            b = inflate_polygon(a, bkm)
            axm.fill(*np.r_[b, b[:1]].T, facecolor="#f5b7a1", alpha=0.35, edgecolor="none")
            axm.fill(*np.r_[a, a[:1]].T, facecolor="#e67e5a", alpha=0.6, edgecolor="#c0392b", lw=0.8)
        g, _, reached = fl["goals"][0]
        axm.plot(*g, marker="*", ms=14, color="#2ca02c" if (reached and (final or k >= n - 1)) else "#1f6feb",
                 mec="k", mew=0.4)
        if routes[0] is not None:
            axm.plot(*routes[0].T, ls="--", color="#555555", lw=1.0)
        if not final and routes[k] is not None:
            axm.plot(*routes[k].T, color="#17becf", lw=1.4)
        tr = np.array([P[own] for P in fl["pos"][: k + 1] if own in P])
        if len(tr) > 1:
            axm.plot(*tr.T, color="#1f77b4", lw=1.8, alpha=0.8)
        P = fl["pos"][min(k, n - 1)]
        for i, q in P.items():
            if i == own:
                los = i in fl["ev"][k][2]
                axm.add_patch(plt.Circle(q, 5 * NM2KM / 2, fill=False, color="#d62728" if los else "#1f6feb", lw=1.0))
                axm.plot(*q, "o", color="#1f77b4", ms=6)
            else:
                tr_i = np.array([Q[i] for Q in fl["pos"][max(0, k - 6): k + 1] if i in Q])
                if len(tr_i) > 1:
                    axm.plot(*tr_i.T, color="#777777", lw=0.8)
                axm.plot(*q, "^", color="#222222", ms=5)
        pad = 4.0
        axm.set_xlim(sec[:, 0].min() - pad, sec[:, 0].max() + pad)
        axm.set_ylim(sec[:, 1].min() - pad, sec[:, 1].max() + pad)
        axm.set_aspect("equal")
        axm.set_xticks([])
        axm.set_yticks([])
        axm.set_title(f"SA, seed {seed}: step {k}/{n - 1}", fontsize=11)
        for ax, y, lab in ((axc, cost, "cheapest\nremaining [km]"), (axn, near, "nearest\naircraft [NM]")):
            ax.clear()
            ax.plot(steps[: k + 1], y[: k + 1], color="#1f77b4", lw=1.4)
            ax.set_xlim(0, n - 1)
            ax.set_ylim(0, np.nanmax(y) * 1.08 if np.isfinite(np.nanmax(y)) else 1)
            ax.set_ylabel(lab, fontsize=9)
            ax.grid(alpha=0.3)
        axn.axhline(5.0, color="#d62728", ls="--", lw=1.0)
        axn.axhspan(0, 5.0, color="#d62728", alpha=0.06)
        axn.set_xlabel("decision step (10 s)", fontsize=9)
        plt.setp(axc.get_xticklabels(), visible=False)

    out = Path(f"{args.out}_seed{seed}")
    out.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for k in list(range(0, n, args.every)) + [n - 1]:
        frame(k)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    frame(n - 1, final=True)
    fig.savefig(str(out) + "_final.png", dpi=200)
    plt.close(fig)
    _gif(images, out, args.duration_ms)


# ---------------------------------------------------------------- MA: grid and traffic
def _ma_panel(ax, fl, k, title, small):
    ax.clear()
    k = min(k, len(fl["pos"]) - 1)
    end = k >= len(fl["pos"]) - 1
    sec = fl["sector"]
    ax.fill(*np.r_[sec, sec[:1]].T, facecolor="#f4f4f4", edgecolor="#888888", lw=0.6 if small else 1.0)
    for a in fl["areas"]:
        ax.fill(*np.r_[a, a[:1]].T, facecolor="#c0392b", alpha=0.35, edgecolor="#922b21", lw=0.5)
    last = {}
    for j, P in enumerate(fl["pos"]):
        for i in P:
            last[i] = j
    for g, ac, reached in fl["goals"]:
        done = reached and k >= last.get(ac, 0)
        ax.plot(*g, marker="*", ms=4 if small else 8, color="#2ca02c" if done else "#1f6feb", mec="k", mew=0.2)
    _, _, los, inarea = fl["ev"][k]
    for i in fl["ctrl"]:
        tr = np.array([P[i] for P in fl["pos"][: k + 1] if i in P])
        if len(tr) > 1:
            ax.plot(*tr.T, color="#1f6feb", lw=0.5 if small else 0.9, alpha=0.6)
        if i in fl["pos"][k] and k <= last.get(i, -1) and not (end and last.get(i, -1) < k):
            bad = i in los or i in inarea
            ax.plot(*fl["pos"][k][i], "o", ms=2.5 if small else 5, color="#d62728" if bad else "#1f6feb")
            if not small:
                ax.add_patch(plt.Circle(fl["pos"][k][i], 5 * NM2KM / 2, fill=False, lw=0.6,
                                        color="#d62728" if bad else "#1f6feb"))
    pad = 3.0
    ax.set_xlim(sec[:, 0].min() - pad, sec[:, 0].max() + pad)
    ax.set_ylim(sec[:, 1].min() - pad, sec[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    n_los, n_area = fl["ev"][k][0], fl["ev"][k][1]
    if small:
        ax.set_title(title + (f"  clean {fl['clean']}/{fl['n']}" if end else ""), fontsize=6, pad=1.5)
    else:
        ax.set_title(f"{title}   t = {fl['t'][k]:.0f} s\nLoS {n_los}   area entries {n_area}"
                     + (f"\nscored: clean {fl['clean']}/{fl['n']}, goal {fl['goal']}" if end else ""), fontsize=9)


def ma_grid(args, mask):
    flights = sorted(_pool([(args.model, "ma", s, mask, args.n_agents[0]) for s in args.seeds], args.workers),
                     key=lambda x: x[0])
    for seed, _, fl in flights:
        print(f"seed {seed}: clean {fl['clean']}/{fl['n']} goal {fl['goal']} intr {fl['intr']:g} area {fl['area']:g}",
              flush=True)
    tot = sum(f["clean"] for *_, f in flights), sum(f["n"] for *_, f in flights)
    print(f"all: clean {tot[0]}/{tot[1]} = {100 * tot[0] / tot[1]:.2f} % (video only, not a competition score)", flush=True)
    cols = args.cols
    rows_n = int(np.ceil(len(flights) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(1.6 * cols, 1.75 * rows_n + 0.4), dpi=args.dpi)
    axes = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.18)
    for ax in axes[len(flights):]:
        ax.axis("off")
    n_frames = max(len(f["pos"]) for *_, f in flights)
    images = []
    for k in list(range(0, n_frames, args.every)) + [n_frames - 1]:
        for ax, (seed, _, fl) in zip(axes, flights):
            _ma_panel(ax, fl, k, f"seed {seed}", True)
        fig.suptitle(f"MA, final set, {len(flights)} seeds: t = {10 * k} s", fontsize=10)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    fig.savefig(args.out + "_final.png", dpi=150)
    plt.close(fig)
    _gif(images, Path(args.out), args.duration_ms)


def ma_traffic(args, mask):
    jobs = [(args.model, "ma", s, mask, n) for s in args.seeds for n in args.n_agents]
    res = {(s, n): fl for s, n, fl in _pool(jobs, args.workers)}
    for seed in args.seeds:
        fls = [(n, res[(seed, n)]) for n in args.n_agents]
        for n, fl in fls:
            print(f"seed {seed} {n} aircraft: clean {fl['clean']}/{fl['n']} goal {fl['goal']} intr {fl['intr']:g} "
                  f"area {fl['area']:g}", flush=True)
        fig, axes = plt.subplots(1, len(fls), figsize=(5.0 * len(fls), 5.6), dpi=args.dpi)
        axes = np.atleast_1d(axes)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.07, wspace=0.03)
        fig.legend(handles=[Line2D([], [], marker="o", color="#1f6feb", lw=0, label="aircraft (2.5 NM circle)"),
                            Line2D([], [], marker="o", color="#d62728", lw=0, label="loss of separation / in area"),
                            Line2D([], [], marker="*", color="#1f6feb", lw=0, ms=9, label="goal"),
                            Line2D([], [], marker="*", color="#2ca02c", lw=0, ms=9, label="goal reached")],
                   loc="lower center", ncol=4, fontsize=8, frameon=False)
        n_frames = max(len(fl["pos"]) for _, fl in fls)
        images = []
        for k in list(range(0, n_frames, args.every)) + [n_frames - 1]:
            for ax, (n, fl) in zip(axes, fls):
                _ma_panel(ax, fl, k, f"{n} aircraft", False)
            fig.canvas.draw()
            images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        out = Path(f"{args.out}_seed{seed}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out) + "_final.png", dpi=150)
        plt.close(fig)
        _gif(images, out, args.duration_ms)


def _gif(images, out, ms):
    images += [images[-1]] * 15
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in images]
    pal[0].save(str(out) + ".gif", save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(f"wrote {out}.gif ({len(images)} frames, {os.path.getsize(str(out) + '.gif') / 1e6:.1f} MB) "
          f"and {out}_final.png", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["sa_route", "ma_grid", "ma_traffic"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--n-agents", type=int, nargs="+", default=[10])
    p.add_argument("--pick", type=int, default=0)
    p.add_argument("--buffer-nm", type=float, default=3.0)
    p.add_argument("--cols", type=int, default=10)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--duration-ms", type=int, default=120)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--out", required=True)
    add_mask_args(p, from_checkpoint=True)
    args = p.parse_args()
    assert 42 not in args.seeds, "seed 42 is the test seed: not used for videos"
    mask = mask_overrides(args)
    dict(sa_route=sa_route, ma_grid=ma_grid, ma_traffic=ma_traffic)[args.mode](args, mask)


if __name__ == "__main__":
    main()
