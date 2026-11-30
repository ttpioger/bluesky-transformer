"""Plot of the route planner (visibility graph + Dijkstra) at chosen decisions of one SA flight (2026-11-30, report).

Flies scenario seed SEED with the final policy, policy only (heading mask off; the route planner is on, as in the
policy's training), and records each route_plan call. Read only: the flight does not change.
For the first decision where the plan is a detour ("path"), and for a later one, it draws in the aircraft frame
(nose up): real areas, areas grown by the margin (graph nodes = their corners), areas grown by 0.9 x margin (edge
check), all free graph edges, the Dijkstra shortest path, the route point 10 km ahead (pure pursuit), the goal.
Usage (snapshot dir as cwd, PYTHONPATH=$W:$W/..): python plot_route.py MODEL SEED OUT.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/tudelft.net/staff-umbrella/rlml/tpioger/claude_tools")
import rl_tf.envs as E
from rl_tf import route as R
from rl_tf.lidar import points_in_polygon, inflate_polygon
import record_final as RF

model, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
calls = []
orig = E.route_plan


def wrapped(zones, goal, margin_km, sector=None, **kw):
    res = orig(zones, goal, margin_km, sector, **kw)
    calls.append(dict(zones=[np.asarray(z, float).reshape(-1, 2) for z in zones], goal=np.asarray(goal, float).reshape(2),
                      m=float(margin_km), sector=None if sector is None else np.asarray(sector, float).reshape(-1, 2),
                      reason=R.LAST_REASON[0], path=None if R.LAST_PATH[0] is None else np.asarray(R.LAST_PATH[0]).copy(),
                      point=np.asarray(res[0], float).reshape(2)))
    return res


E.route_plan = wrapped
scen, frames, rows, ids = RF.fly(model, "sa", seed, {"heading_mask": 0})
r = list(rows.values())[0]
print(f"seed {seed}: {len(calls)} route calls, reasons:", {k: sum(c['reason'] == k for c in calls) for k in set(c['reason'] for c in calls)},
      "| goal", r["waypoint_reached"], "intr", r["intrusion_events"], "area", r["restricted_area_events"])
det = [k for k, c in enumerate(calls) if c["reason"] == "path"]
if not det:
    print("no detour in this flight"); sys.exit(0)
pick = [det[0], det[len(det) // 2]] if len(det) > 3 else [det[0]]


def graph(c):
    """Rebuild what route_plan did for the margin it used (same rules as rl_tf/route.py)."""
    real = [z for z in c["zones"] if len(z) >= 3]
    goal, o = c["goal"], np.zeros((1, 2))
    sec = c["sector"] if c["sector"] is not None and points_in_polygon(o, c["sector"])[0] else None
    for f in R.MARGINS:
        m = c["m"] * f
        check = [inflate_polygon(v, R.CHECK_FRAC * m) for v in real]
        if any(points_in_polygon(o, q)[0] or points_in_polygon(goal[None, :], q)[0] for q in check):
            continue
        node = [inflate_polygon(v, m) for v in real]
        nodes = [np.zeros(2), goal] + [v for poly in node for v in poly
                                       if not any(points_in_polygon(v[None, :], q)[0] for q in check)
                                       and (sec is None or points_in_polygon(v[None, :], sec)[0])]
        X = np.asarray(nodes)
        i, j = np.triu_indices(len(X), k=1)
        p = np.concatenate(check); q = np.concatenate([np.roll(z, -1, axis=0) for z in check])
        free = R.segments_free(X[i], X[j], p, q)
        mid = 0.5 * (X[i] + X[j])
        for z in check:
            free &= ~points_in_polygon(mid, z)
        return m, real, node, check, X, [(X[a], X[b]) for a, b in zip(i[free], j[free])]
    return None


P = lambda a: (a[..., 1], a[..., 0])                    # own frame (x nose, y starboard) -> plot (starboard right, nose up)
fig, axes = plt.subplots(1, len(pick), figsize=(6.2 * len(pick), 6.6), dpi=150)
axes = np.atleast_1d(axes)
for ax, k in zip(axes, pick):
    c = calls[k]
    g = graph(c)
    if g is None:
        ax.set_title("margin fallback: not drawn"); continue
    m, real, node, check, X, edges = g
    if c["sector"] is not None:
        s = np.vstack([c["sector"], c["sector"][:1]]); ax.plot(*P(s), color="#888", lw=1)
    for z in node:
        zz = np.vstack([z, z[:1]]); ax.fill(*P(zz), color="#c0392b", alpha=0.10); ax.plot(*P(zz), color="#c0392b", lw=0.8, ls="--")
    for z in real:
        ax.fill(*P(z), color="#c0392b", alpha=0.45, lw=0)
    for a, b in edges:
        ax.plot(*P(np.stack([a, b])), color="#4a7bd0", lw=0.5, alpha=0.35)
    ax.scatter(*P(X[2:]), s=10, color="#1f3f7a", zorder=3)
    if c["path"] is not None:
        ax.plot(*P(c["path"]), color="#111", lw=2.4, zorder=4)
    ax.scatter(*P(c["point"]), s=70, color="#c71585", zorder=5, edgecolor="white")
    ax.scatter([0], [0], marker="^", s=120, color="#1f6feb", zorder=6, edgecolor="white")
    ax.scatter(*P(c["goal"]), marker="*", s=220, color="#2ca02c", zorder=6, edgecolor="k", linewidths=0.5)
    ax.set_aspect("equal"); ax.grid(alpha=0.2)
    ax.set_xlabel("km to starboard (aircraft frame)"); ax.set_ylabel("km ahead (nose up)")
    ax.set_title(f"decision {k + 1}: {len(X)} nodes, {len(edges)} free edges, margin {m:g} km", fontsize=10)
from matplotlib.lines import Line2D
h = [Line2D([], [], color="#c0392b", lw=6, alpha=0.45, label="restricted area"),
     Line2D([], [], color="#c0392b", lw=1, ls="--", label=f"area grown by the margin (corners = graph nodes)"),
     Line2D([], [], color="#4a7bd0", lw=1, label="free graph edge (crosses no area)"),
     Line2D([], [], color="#111", lw=2.4, label="shortest path (Dijkstra)"),
     Line2D([], [], marker="o", color="#c71585", lw=0, label="route point, 10 km ahead"),
     Line2D([], [], marker="^", color="#1f6feb", lw=0, label="aircraft"),
     Line2D([], [], marker="*", color="#2ca02c", lw=0, ms=12, label="goal")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, frameon=False)
fig.suptitle(f"Route planner, SA scenario seed {seed} (policy only, final policy)", fontsize=12)
fig.subplots_adjust(bottom=0.16, top=0.9, wspace=0.25)
fig.savefig(out)
print("wrote", out, "decisions", [k + 1 for k in pick])
