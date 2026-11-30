"""The shield of the final multi-agent method (set GRAB_s10p6_k15): rules that check and correct the heading that
the policy requests, at each decision (10 s) and for each aircraft.

The policy action a[0] in [-1, 1] requests the heading "reference bearing + a[0] * goal_offset_deg". The reference
bearing is the bearing to the next point of the route around the restricted areas (rl_tf/route.py), or to the goal.
The shield tests the requested heading. If the test fails, it flies the nearest heading of a grid (step STEP_DEG)
that passes. The speed action changes only in the cases given below.

Tests of a heading (arc mode: along the predicted flight path, with the BlueSky turn rate):
1. Static test: the path does not enter a restricted area (grown by mask_margin_km) and does not leave the sector
   within mask_dist_km. Dead-end test (mask_deadend_km): the path is free for a longer distance, or a full turning
   circle is free after the next decision interval.
2. Traffic test (mask_intruders): the predicted distance to each other aircraft stays above INTR_NM over
   INTR_HORIZON_S. The other aircraft are predicted along their last commanded heading (mask_intent).
3. Preference (mask_pref_nm): among the headings that pass, one with a larger predicted distance is taken first.
Trap (no grid heading passes): the trap fallback searches the full circle and three own speeds (mask_fb2), with the
ranks of mask_trap_rules and the weaker turning-circle test of mask_tight.

Rules around the route (rl_tf/envs.py): route options and progress guard (mask_route_budget, mask_route_guard), one-way
rule for narrow passages (mask_route_oneway_km, mask_oneway_orbit), goals inside or behind areas (mask_area_goal,
mask_rescue), limit-orbit breaker (mask_orbit_*), slow turn near the goal (mask_goal_slow).

Frame: own aircraft at the origin, x = nose, y = starboard, km (rl_tf/lidar.py). Angles in degrees, positive =
starboard. Offsets are relative to the reference bearing; goal_rel_deg = reference bearing minus own heading.
"""
from __future__ import annotations
import numpy as np
from .lidar import ray_segments, polygon_edges, points_in_polygon, inflate_polygon

# The settings of the shield: (key, value of the final set = default, allowed values or None, text).
# A flag (--mask-dist-km 12) changes one value for an ablation run. The final results use the defaults.
FLAGS = [
    ("heading_mask", 1, (0, 1), "1 = the shield is on. 0 = the policy flies alone (the route options stay)."),
    ("mask_mode", "arc", ("ray", "arc"),
     "arc = a heading is tested along the predicted flight path (turn at the BlueSky turn rate, then straight). "
     "ray = along a straight line from the own position (first version; static test only)."),
    ("mask_dist_km", 9.6, None,
     "Block distance: a heading fails if its path meets an area or the sector edge within this distance (km; "
     "about 2 turn radii)."),
    ("mask_margin_km", 0.5, None, "The static test sees each restricted area grown by this margin (km)."),
    ("mask_deadend_km", 25.0, None,
     "Dead-end test: a heading also needs a free path of this length (km) or a free turning circle after the next "
     "decision interval. 0 = off."),
    ("mask_intruders", 1, (0, 1), "1 = the traffic test is on (arc mode)."),
    ("mask_intent", 2, (0, 1, 2),
     "Prediction of the other aircraft: 0 = straight line; 1 = turn to the last commanded heading, clipped to one "
     "decision; 2 = turn to the full commanded heading, also in the trap fallback, and the track ends at the goal."),
    ("mask_pref_nm", 7.0, None,
     "Among the headings that pass, prefer one with a predicted distance of at least this value (NM). 0 = off."),
    ("mask_pref_req", 1, (0, 1),
     "1 = a request that passes with a predicted distance below mask_pref_nm also moves to a preferred heading."),
    ("mask_near_nm", 5.2, None,
     "An aircraft already nearer than INTR_NM stays in the traffic test with the threshold min(this value, 0.98 x "
     "its distance) (NM). 0 = such an aircraft is left out."),
    ("mask_near_floor_nm", 5.03, None,
     "Least threshold (NM) of mask_near_nm; an aircraft already in loss of separation is left out. 0 = off."),
    ("mask_fb2", 1, (0, 1),
     "1 = trap fallback: search the full circle and the own speed -FB2_DV_MS, 0, +FB2_DV_MS (arc mode)."),
    ("mask_trap_rules", 2, None,
     "Trap ranks, sum of: 1 = in a shared trap (two aircraft in trap fallback within TRAP_PAIR_KM) the aircraft with "
     "the lower index keeps its heading; 2 = a loss of separation is worse than an area entry or a sector exit; "
     "4 = the aircraft that gives way tests the lower speed first. 0 = off."),
    ("mask_trap_los_nm", 5.2, None,
     "mask_trap_rules 2: a statically free heading with a predicted distance of at least this value (NM) ranks "
     "before an area entry."),
    ("mask_tight", 2, (0, 1, 2),
     "Trap: headings that keep a free turning circle (weaker static test). 1 = before the full-circle fallback; "
     "2 = after its first rule. 0 = off."),
    ("mask_route", 1, (0, 1),
     "1 = the reference bearing is the bearing to the next point of the shortest path around the areas."),
    ("mask_route_km", 5.0, None, "Margin of the route around each area (km)."),
    ("mask_route_obs", 2, (0, 1, 2),
     "The policy observes the route point as its goal: 1 = the route point; 2 = the same direction at the "
     "remaining path length. 0 = the real goal."),
    ("mask_route_progress", 1, (0, 1),
     "1 = the route progress guard measures the remaining path length. 0 = the straight goal distance."),
    ("mask_route_guard", 2, (0, 1, 2),
     "Route progress guard (no progress over ROUTE_WINDOW decisions): 1 = the route goes off for the rest of the "
     "flight; 2 = the route goes to its next option (margin, margin / 2, margin / 4) and goes off after the last "
     "one; 0 = no guard."),
    ("mask_route_budget", 0.8, None,
     "The route must fit in the time left: the planner takes the first route option whose length is at most this "
     "share of (time left x ground speed). 0 = off."),
    ("mask_route_oneway_km", 30.0, None,
     "One-way rule for passages narrower than this (km) between two areas or an area and the sector edge: if two "
     "aircraft would use a passage in opposite directions at the same time, one of them plans around it. 0 = off."),
    ("mask_oneway_orbit", 1, None,
     "One-way rule: full turns per flight for an aircraft that must give way, has no other route and is 80 to 500 s "
     "before the passage. 0 = off."),
    ("mask_area_goal", 2, (0, 1, 2),
     "Goals at areas. 1 = the goal capture circle ends the path test; an area that holds the goal deeper than "
     "GOAL_DEEP_KM is left out; a goal near an area edge gets an approach point; the shield stays on inside an "
     "area. 2 = also: cross the areas on the straight line to the goal when the route is too long for the time left."),
    ("mask_cross_share", 1.0, None,
     "mask_area_goal 2: cross when the shortest route is longer than this share of the distance the aircraft can "
     "still fly."),
    ("mask_cross_persist", 6, None,
     "mask_area_goal 2: count of route plans in a row with the test above true before the crossing."),
    ("mask_rescue", 1.5, None,
     "Goal rescue: with the route off or no route plan, cross the areas on the straight line to the goal when "
     "(time left x ground speed) < this value x straight goal distance. 0 = off."),
    ("mask_goal_slow", 1, (0, 1),
     "1 = speed action -1 within GOAL_SLOW_KM of the goal when the goal is more than GOAL_SLOW_DEG off the nose "
     "(the turn radius is larger than the capture radius)."),
    ("mask_orbit_break", 6, None,
     "Limit-orbit breaker: after this count of decisions in a row with the request at its limit, free headings and "
     "no fall of the goal distance, the route comes back and the request is the reference heading. 0 = off."),
    ("mask_orbit_hold", 12, None, "Breaker: decisions with the reference heading as the request."),
    ("mask_orbit_sticky", 1, (0, 1),
     "Breaker: 1 = after the first break of a flight, the request is the reference heading while the headings are free."),
    ("mask_orbit_guard", 1, (0, 1), "Breaker: 1 = break whenever the route is off and the headings are free."),
    ("mask_orbit_deadline", 0.8, None,
     "Breaker: reference heading and speed action +1 when the way left is longer than this share of (time left x "
     "ground speed). 0 = off."),
    ("mask_orbit_clear_km", 30.0, None, "Breaker: no override with another aircraft within this distance (km). 0 = off."),
]
MASK_DEFAULTS = {key: value for key, value, _, _ in FLAGS}
MASK_KEYS = list(MASK_DEFAULTS)

# Fixed values of the final set.
ARC_DT_S = 2.0             # sample time of the predicted paths (s)
ARC_FALLBACK_FACTOR = 3.0  # the fallback ranks the free path up to this times the block distance
STEP_DEG = 10.0            # grid of the candidate headings (degrees)
INTR_NM = 5.5              # traffic test: least predicted distance to another aircraft (NM)
INTR_HORIZON_S = 120.0     # traffic test: prediction horizon (s)
FB2_DV_MS = 10.0           # trap fallback: own speed change that is tested (m/s; speed action -1 / +1)
FB2_NEAR_T0_S = 30.0       # trap fallback: an aircraft already nearer than INTR_NM counts from this time on (s)
TIGHT_T_S = 10.0           # decision interval used by the turning-circle test (s)
CAP_KM = 4.6               # goal capture radius used by the path test (competition: 5.0 km, sampled each second)
TRAP_LOS_KM = 5.0 * 1.852  # a predicted distance below this is a loss of separation (5 NM)
TRAP_PAIR_KM = 40.0        # two aircraft in trap fallback within this distance share the trap
GOAL_DEEP_KM = 3.5         # goal deeper than this inside an area: the area is left out for this aircraft
GOAL_NEAR_KM = 1.5         # goal nearer than this to an area (outside): approach point moved to this distance
GOAL_SLOW_KM = 15.0        # mask_goal_slow: distance to the goal
GOAL_SLOW_DEG = 40.0       # mask_goal_slow: angle of the goal off the nose
ONEWAY_BUFFER_S = 60.0     # one-way rule: two uses of a passage nearer in time than this are "at the same time"
ORBIT_STEPS = 23           # one-way rule: decisions of one full turn
ORBIT_LIM_DEG = 75.0       # breaker: a request at or beyond this offset is "at its limit"
ORBIT_FREE_SHARE = 15.0 / 19.0   # breaker: share of the grid headings that must pass the tests
ORBIT_FALL_KM = 2.0        # breaker: fall of the goal distance over the run that stops a break
CROSS_SHARE = 0.9          # mask_cross_share when the key is absent


def add_mask_args(p):
    """One flag per shield setting (--mask-dist-km for mask_dist_km). Default: the value of the final set."""
    for key, value, choices, text in FLAGS:
        p.add_argument("--" + key.replace("_", "-"), type=type(value), choices=choices, default=value,
                       help=f"{text} Default: {value}.")


def mask_values(args):
    """The shield settings of the parsed flags: {key: value}."""
    return {k: getattr(args, k) for k in MASK_KEYS}


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def mask_geometry(zones, sector, margin_km=0.0):
    """Edges for the mask from the polygons of one observation (own frame, km).
    Returns None if the own aircraft is inside a mask area (no mask), else (p, q) of all blocking edges."""
    polys = [np.asarray(z, dtype=np.float64).reshape(-1, 2) for z in zones]
    polys = [inflate_polygon(v, margin_km) if margin_km > 0.0 else v for v in polys if len(v) >= 3]
    origin = np.zeros((1, 2))
    if any(points_in_polygon(origin, v)[0] for v in polys):
        return None
    if sector is not None:
        s = np.asarray(sector, dtype=np.float64).reshape(-1, 2)
        if len(s) >= 3 and points_in_polygon(origin, s)[0]:   # outside the sector: the edge does not block
            polys = polys + [s]
    return polygon_edges(polys)


def free_distance(edges, rel_deg):
    """Distance (km) along each heading rel_deg (own frame, degrees) to the first blocking edge; inf = none."""
    rel = np.atleast_1d(np.asarray(rel_deg, dtype=np.float64))
    p, q = edges
    if len(p) == 0:
        return np.full(len(rel), np.inf)
    a = np.deg2rad(rel)
    return ray_segments(np.stack([np.cos(a), np.sin(a)], axis=1), p, q).min(axis=1)


def choose_offset(edges, goal_rel_deg, req_off, cur_off, goal_offset_deg, dist_km, step_deg, goal_km=np.inf):
    """Offset (degrees from the goal bearing) to fly. Returns (offset, projected, fallback).
    edges: mask_geometry output (None = no mask). req_off: requested offset. cur_off: current heading as an
    offset from the goal bearing (for the tie rule). goal_km: distance to the goal (see the module text)."""
    if edges is None:
        return float(req_off), False, False
    dist_km = min(float(dist_km), float(goal_km))
    if free_distance(edges, goal_rel_deg + req_off)[0] >= dist_km:
        return float(req_off), False, False
    G = float(goal_offset_deg)
    n = int(round(2.0 * G / float(step_deg)))
    cand = np.linspace(-G, G, n + 1)
    d = free_distance(edges, goal_rel_deg + cand)
    ok = d >= dist_km
    if not ok.any():
        return float(cand[int(d.argmax())]), True, True
    gap = np.abs(cand - req_off)
    best = gap[ok].min()
    tied = np.flatnonzero(ok & (np.abs(gap - best) <= 1e-9))
    k = tied[int(np.abs(cand[tied] - cur_off).argmin())]
    return float(cand[k]), True, False


def mask_settings(v2):
    """The mask part of a v2 dict (for JSON outputs)."""
    return {k: v2.get(k, MASK_DEFAULTS[k]) for k in MASK_KEYS}


def mask_polys(zones, sector, margin_km=0.0, keep_inside=False, cap=None):
    """Arc mode: (areas, sector or None) from the polygons of one observation, or None if the own aircraft is inside
    a mask area (no mask). The sector is None when it does not block (the own aircraft is outside it).
    keep_inside (mask_area_goal): inside an area, the other areas still block (never None). cap: (x, y, radius km) of
    the goal capture circle, third item of the result (see free_path)."""
    polys = [np.asarray(z, dtype=np.float64).reshape(-1, 2) for z in zones]
    origin = np.zeros((1, 2))
    if keep_inside:                                    # per area: grown; inside the margin band: real; inside: left out
        out = []
        for v in polys:
            if len(v) < 3:
                continue
            w = inflate_polygon(v, margin_km) if margin_km > 0.0 else v
            if not points_in_polygon(origin, w)[0]:
                out.append(w)
            elif margin_km > 0.0 and not points_in_polygon(origin, v)[0]:
                out.append(v)
        polys = out
    else:
        polys = [inflate_polygon(v, margin_km) if margin_km > 0.0 else v for v in polys if len(v) >= 3]
        if any(points_in_polygon(origin, v)[0] for v in polys):
            return None
    sec = None
    if sector is not None:
        s = np.asarray(sector, dtype=np.float64).reshape(-1, 2)
        if len(s) >= 3 and points_in_polygon(origin, s)[0]:
            sec = s
    return (polys, sec) if cap is None else (polys, sec, cap)


def arc_paths(target_rel_deg, speed_ms, turn_rate_dps, length_km, dt=ARC_DT_S):
    """Predicted positions (own frame, km) for each target heading [C]: turn from heading 0 (the nose) toward the
    target at turn_rate_dps (shortest way), then straight. Returns points [C, P, 2] at the path lengths [P] (km)."""
    tgt = _wrap(np.atleast_1d(np.asarray(target_rel_deg, dtype=np.float64)))
    step_km = speed_ms * dt / 1000.0
    n = max(1, int(np.ceil(length_km / max(step_km, 1e-6))))
    t = dt * np.arange(n)                              # heading during each sample interval (start of the interval)
    h = np.sign(tgt)[:, None] * np.minimum(turn_rate_dps * t[None, :], np.abs(tgt)[:, None])
    a = np.deg2rad(h)
    pts = np.cumsum(np.stack([np.cos(a), np.sin(a)], axis=-1) * step_km, axis=1)
    return pts, step_km * np.arange(1, n + 1)


def free_path(geo, target_rel_deg, speed_ms, turn_rate_dps, length_km):
    """Path length (km) to the first point inside a mask area or outside the sector, per target; inf = none."""
    pts, s = arc_paths(target_rel_deg, speed_ms, turn_rate_dps, length_km)
    C, P = pts.shape[:2]
    flat = pts.reshape(-1, 2)
    bad = np.zeros(C * P, dtype=bool)
    areas, sec = geo[0], geo[1]
    for v in areas:
        bad |= points_in_polygon(flat, v)
    if sec is not None:
        bad |= ~points_in_polygon(flat, sec)
    bad = bad.reshape(C, P)
    if len(geo) > 2 and geo[2] is not None:            # mask_area_goal: the flight ends in the goal capture circle
        gx, gy, gr = geo[2]
        bad &= ~np.maximum.accumulate(np.hypot(pts[..., 0] - gx, pts[..., 1] - gy) < gr, axis=1)
    first = np.where(bad.any(axis=1), bad.argmax(axis=1), -1)
    return np.where(first >= 0, s[np.maximum(first, 0)], np.inf)


def min_separation(target_rel_deg, speed_ms, turn_rate_dps, intr):
    """Least distance (km) over the horizon between the predicted own path (per target) and the constant-velocity
    tracks of the other aircraft. intr: dict(pos [M, 2] km, vel [M, 2] m/s, own frame, absolute velocity;
    sep_km; horizon_s). Aircraft already nearer than sep_km are left out. inf = no aircraft."""
    pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
    d0 = np.hypot(pos[:, 0], pos[:, 1])
    near_km = float(intr.get("near_km", 0.0))
    if near_km > 0.0:                                  # mask_near_nm (2026-11-24): near aircraft stay, own threshold
        keep = np.ones(len(pos), dtype=bool)
        lo = 0.98 * d0
        if intr.get("near_floor_km", 0.0) > 0.0:       # 2026-11-26 (port of the SA rule): never below LoS + margin
            lo = np.maximum(lo, float(intr["near_floor_km"]))
            keep = d0 >= 5.0 * 1.852                   # an aircraft already in LoS is left out (as without the rule)
        thr = np.where(d0 >= intr["sep_km"], intr["sep_km"], np.minimum(near_km, lo))
        scale = intr["sep_km"] / np.maximum(thr, 1e-6)  # distance x scale >= sep_km  <=>  distance >= threshold
    else:
        keep = d0 >= intr["sep_km"]
        scale = np.ones(len(pos))
    pos, vel, scale = pos[keep], vel[keep], scale[keep]
    n_t = len(np.atleast_1d(target_rel_deg))
    if len(pos) == 0:
        return np.full(n_t, np.inf)
    pts, _ = arc_paths(target_rel_deg, speed_ms, turn_rate_dps, speed_ms * intr["horizon_s"] / 1000.0)
    t = ARC_DT_S * np.arange(1, pts.shape[1] + 1)                     # time of each path point (s)
    other = pos[None, :, :] + vel[None, :, :] * t[:, None, None] / 1000.0   # [P, M, 2]
    if intr.get("tracks") is not None:                 # mask_intent: predicted tracks [M, P0, 2] at the same times
        tr = np.asarray(intr["tracks"], dtype=np.float64)[keep]
        P = len(t)
        if tr.shape[1] < P:                            # extend with the last step
            last = tr[:, -1:, :] + (tr[:, -1:, :] - tr[:, -2:-1, :]) * np.arange(1, P - tr.shape[1] + 1)[None, :, None]
            tr = np.concatenate([tr, last], axis=1)
        other = np.transpose(tr[:, :P, :], (1, 0, 2))
    d = np.linalg.norm(pts[:, :, None, :] - other[None], axis=-1) * scale[None, None, :]   # [C, P, M]
    return d.min(axis=(1, 2))


def choose_offset_arc(geo, goal_rel_deg, req_off, cur_off, goal_offset_deg, dist_km, step_deg, speed_ms,
                      turn_rate_dps, goal_km=np.inf, intr=None, pref_km=0.0, pref_req=0, deadend_km=0.0):
    """Arc mode of choose_offset (same rules; the free distance is along the predicted path). intr: see
    min_separation (None = static geometry only)."""
    if geo is None and intr is None:
        return float(req_off), False, False
    if geo is None:                                    # inside an area: only the intruder part
        geo = ([], None)
    dist_km = min(float(dist_km), float(goal_km))
    req_ok = free_path(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps, dist_km)[0] >= dist_km
    if req_ok and deadend_km > 0.0:                    # dead-end test (2026-11-25): long free path or a turning circle
        req_ok = bool(free_path(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps, ARC_FALLBACK_FACTOR * dist_km)[0]
                      >= deadend_km or loiter_ok(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps)[0])
    soft = False                                       # free but marginal request (mask_pref_req, 2026-11-24)
    if req_ok and intr is not None:
        rsep = min_separation(goal_rel_deg + req_off, speed_ms, turn_rate_dps, intr)[0]
        req_ok = rsep >= intr["sep_km"]
        soft = bool(req_ok and pref_req and pref_km > 0.0 and rsep < pref_km)
    if req_ok and not soft:
        return float(req_off), False, False
    G = float(goal_offset_deg)
    n = int(round(2.0 * G / float(step_deg)))
    cand = np.linspace(-G, G, n + 1)
    d = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, ARC_FALLBACK_FACTOR * dist_km)
    ok_s = d >= dist_km
    if deadend_km > 0.0 and ok_s.any():
        ok_d = ok_s & ((d >= deadend_km) | loiter_ok(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps))
        if ok_d.any():                                 # no heading passes the dead-end test: the block-distance test
            ok_s = ok_d
    ok = ok_s
    if intr is not None:
        sep = min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, intr)
        ok = ok_s & (sep >= intr["sep_km"])
    if not ok.any():
        if soft:                                       # the request is free (only marginal): keep it (bug fix 2026-11-24)
            return float(req_off), False, False
        if intr is not None and ok_s.any():
            k = np.flatnonzero(ok_s)[int(sep[ok_s].argmax())]
            return float(cand[k]), True, True
        return float(cand[int(d.argmax())]), True, True
    if intr is not None and pref_km > 0.0:             # prefer a separation margin (2026-11-24)
        sep_p = sep if not intr.get("near_km", 0.0) else \
            min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, dict(intr, near_km=0.0))   # unscaled (fix)
        okp = ok & (sep_p >= pref_km)
        if okp.any():
            ok = okp
        elif soft:
            return float(req_off), False, False        # marginal request, but no better heading: keep it
    gap = np.abs(cand - req_off)
    best = gap[ok].min()
    tied = np.flatnonzero(ok & (np.abs(gap - best) <= 1e-9))
    k = tied[int(np.abs(cand[tied] - cur_off).argmin())]
    return float(cand[k]), True, False


def offset_check(geo, goal_rel_deg, offs, dist_km, speed_ms, turn_rate_dps, goal_km=np.inf, intr=None):
    """For offsets offs (degrees from the reference bearing): (statically free [N] bool, predicted separation [N] km;
    inf without traffic). Same tests as the request test of choose_offset_arc."""
    if geo is None:
        geo = ([], None)
    dk = min(float(dist_km), float(goal_km))
    offs = np.atleast_1d(np.asarray(offs, dtype=np.float64))
    st = free_path(geo, goal_rel_deg + offs, speed_ms, turn_rate_dps, dk) >= dk
    sep = min_separation(goal_rel_deg + offs, speed_ms, turn_rate_dps, intr) if intr is not None \
        else np.full(len(offs), np.inf)
    return st, sep


def loiter_ok(geo, target_rel_deg, speed_ms, turn_rate_dps, t_s=TIGHT_T_S, n=36):
    """Per target heading: True if the path of the next t_s seconds is free and, at its end, the left or the right
    full-rate turning circle is free of the mask areas and inside the sector (mask_tight)."""
    if geo is None:
        geo = ([], None)
    areas, sec = geo[0], geo[1]
    tgt = _wrap(np.atleast_1d(np.asarray(target_rel_deg, dtype=np.float64)))
    pts, _ = arc_paths(tgt, speed_ms, turn_rate_dps, speed_ms * t_s / 1000.0)
    C, P = pts.shape[:2]

    def bad(q):
        b = np.zeros(len(q), dtype=bool)
        for v in areas:
            b |= points_in_polygon(q, v)
        if sec is not None:
            b |= ~points_in_polygon(q, sec)
        return b

    path_ok = ~bad(pts.reshape(-1, 2)).reshape(C, P).any(axis=1)
    h1 = np.deg2rad(np.sign(tgt) * np.minimum(turn_rate_dps * t_s, np.abs(tgt)))     # heading at the end of the interval
    p1 = pts[:, -1, :]
    R = speed_ms / max(np.deg2rad(turn_rate_dps), 1e-9) / 1000.0
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = R * np.stack([np.cos(phi), np.sin(phi)], axis=1)                          # [n, 2]
    ok = np.zeros(C, dtype=bool)
    for side in (1.0, -1.0):                           # right, left: centre = position +- R x right normal
        c = p1 + side * R * np.stack([-np.sin(h1), np.cos(h1)], axis=1)
        ok |= ~bad((c[:, None, :] + ring[None, :, :]).reshape(-1, 2)).reshape(C, n).any(axis=1)
    return path_ok & ok


def choose_tight(geo, goal_rel_deg, req_off, cur_off, goal_offset_deg, step_deg, speed_ms, turn_rate_dps, intr,
                 pref_km=0.0, full=False):
    """mask_tight: the candidate nearest to the request that keeps a free turning circle and the traffic separation
    (preferred separation first). full: candidates over the full circle. Returns the offset or None."""
    if intr is None:
        return None
    G = float(goal_offset_deg)
    cand = np.arange(-180.0, 180.0, float(step_deg)) if full else np.linspace(-G, G, int(round(2.0 * G / float(step_deg))) + 1)
    ok = loiter_ok(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps)
    if not ok.any():
        return None
    sep = min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, intr)
    ok &= sep >= intr["sep_km"]
    if not ok.any():
        return None
    if pref_km > 0.0 and (ok & (sep >= pref_km)).any():
        ok &= sep >= pref_km
    gap = np.abs(_wrap(cand - req_off))
    best = gap[ok].min()
    tied = np.flatnonzero(ok & (np.abs(gap - best) <= 1e-9))
    return float(cand[tied[int(np.abs(_wrap(cand[tied] - cur_off)).argmin())]])


def separation_all(target_rel_deg, speed_ms, turn_rate_dps, intr, t0_near=FB2_NEAR_T0_S):
    """As min_separation, but aircraft already nearer than sep_km are kept: for them only the path points from
    t0_near seconds on count (so the candidate that opens the distance scores higher). Returns [C] km."""
    pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
    n_t = len(np.atleast_1d(target_rel_deg))
    if len(pos) == 0:
        return np.full(n_t, np.inf)
    pts, _ = arc_paths(target_rel_deg, speed_ms, turn_rate_dps, speed_ms * intr["horizon_s"] / 1000.0)
    t = ARC_DT_S * np.arange(1, pts.shape[1] + 1)
    other = pos[None, :, :] + vel[None, :, :] * t[:, None, None] / 1000.0
    if intr.get("fb_tracks") and intr.get("tracks") is not None:           # mask_intent 2: commanded tracks
        tr = np.asarray(intr["tracks"], dtype=np.float64)
        P = len(t)
        if tr.shape[1] < P:
            last = tr[:, -1:, :] + (tr[:, -1:, :] - tr[:, -2:-1, :]) * np.arange(1, P - tr.shape[1] + 1)[None, :, None]
            tr = np.concatenate([tr, last], axis=1)
        other = np.transpose(tr[:, :P, :], (1, 0, 2))
    d = np.linalg.norm(pts[:, :, None, :] - other[None], axis=-1)          # [C, P, M]
    near = np.hypot(pos[:, 0], pos[:, 1]) < intr["sep_km"]
    if near.any():
        d[:, t < t0_near, :] = np.where(near[None, None, :], np.inf, d[:, t < t0_near, :])
    return d.min(axis=(1, 2))


def choose_trap_fb2(geo, goal_rel_deg, req_off, cur_off, dist_km, step_deg, speed_ms, turn_rate_dps, goal_km,
                    intr, dv_ms):
    """Trap fallback of fb2 (call it only when choose_offset_arc returned fallback=True).
    Candidates: offsets over the full circle x own speed (-dv, 0, +dv). Rules, in order:
    1. statically free and separation >= sep_km: the offset nearest to req_off, then speed 0 first, then the side
       nearer to the current heading; 2. statically free: the largest separation; 3. the longest free path (speed 0).
    Returns (offset deg, speed action -1/0/+1)."""
    if geo is None:
        geo = ([], None)
    dkm = min(float(dist_km), float(goal_km))
    cand = np.arange(-180.0, 180.0, float(step_deg))
    d = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, ARC_FALLBACK_FACTOR * dkm)
    ok_s = d >= dkm
    if not ok_s.any():
        return float(cand[int(d.argmax())]), 0
    if intr is None:                                   # static trap only: the free offset nearest to the request
        gap = np.abs(_wrap(cand - req_off))
        gap = np.where(ok_s, gap, np.inf)
        best = gap.min()
        tied = np.flatnonzero(np.abs(gap - best) <= 1e-9)
        k = tied[int(np.abs(_wrap(cand[tied] - cur_off)).argmin())]
        return float(cand[k]), 0
    best_key, best_sep = None, None
    for spd, dv in ((0, 0.0), (-1, -float(dv_ms)), (1, float(dv_ms))):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v            # same bank angle: rate ~ 1 / speed
        sep = separation_all(goal_rel_deg + cand, v, rate, intr)
        for k in np.flatnonzero(ok_s):
            key = (0 if sep[k] >= intr["sep_km"] else 1, abs(_wrap(cand[k] - req_off)) if sep[k] >= intr["sep_km"]
                   else -sep[k], abs(spd), abs(_wrap(cand[k] - cur_off)))
            if best_key is None or key < best_key:
                best_key, best_sep = key, (float(cand[k]), spd)
    return best_sep


def choose_trap_fb3(geo, goal_rel_deg, req_off, cur_off, dist_km, step_deg, speed_ms, turn_rate_dps, goal_km,
                    intr, dv_ms, los_first=False, yield_slow=False, los_km=None):
    """Trap fallback with the MA trap rules of 2026-11-25 (mask_trap_rules); as choose_trap_fb2 with other ranks.
    Candidates: offsets over the full circle x own speed. Levels, best first:
    0   statically free, separation >= sep_km: nearest to req_off (as fb2 rule 1);
    0.5 (los_first) statically free, separation >= TRAP_LOS_KM (5 NM: inside the margin, no loss of separation):
        the largest separation;
    1   (los_first) NOT statically free (area entry or sector exit), separation >= sep_km: the longest free path
        before the area or the edge, then nearest to req_off;
    2   statically free, predicted loss of separation: the largest separation (as fb2 rule 2);
    3   nothing: the longest free path (as fb2 rule 3).
    yield_slow: the lower speed is tested first, and levels >= 2 use the speed action -1.
    Returns (offset deg, speed action -1 / 0 / +1, level)."""
    if geo is None:
        geo = ([], None)
    dkm = min(float(dist_km), float(goal_km))
    cand = np.arange(-180.0, 180.0, float(step_deg))
    d = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, ARC_FALLBACK_FACTOR * dkm)
    ok_s = d >= dkm
    if intr is None:
        o, s = choose_trap_fb2(geo, goal_rel_deg, req_off, cur_off, dist_km, step_deg, speed_ms, turn_rate_dps, goal_km,
                               None, dv_ms)
        return o, s, (0 if ok_s.any() else 3)
    speeds = ((-1, -float(dv_ms)), (0, 0.0), (1, float(dv_ms))) if yield_slow else \
        ((0, 0.0), (-1, -float(dv_ms)), (1, float(dv_ms)))
    best_key, best = None, None
    for rank, (spd, dv) in enumerate(speeds):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v            # same bank angle: rate ~ 1 / speed
        sep = separation_all(goal_rel_deg + cand, v, rate, intr)
        for k in range(len(cand)):
            sep_ok = sep[k] >= intr["sep_km"]
            if ok_s[k] and sep_ok:
                key = (0.0, abs(_wrap(cand[k] - req_off)), rank, abs(_wrap(cand[k] - cur_off)))
            elif ok_s[k] and los_first and sep[k] >= (TRAP_LOS_KM if los_km is None else los_km):
                key = (0.5, -sep[k], rank, abs(_wrap(cand[k] - cur_off)))
            elif sep_ok and los_first:
                key = (1.0, -d[k], rank, abs(_wrap(cand[k] - req_off)))
            elif ok_s[k]:
                key = (2.0, -sep[k], rank, abs(_wrap(cand[k] - cur_off)))
            else:
                continue
            if best_key is None or key < best_key:
                best_key, best = key, (float(cand[k]), spd)
    if best is None:
        return float(cand[int(d.argmax())]), (-1 if yield_slow else 0), 3
    if yield_slow and best_key[0] >= 2.0:
        best = (best[0], -1)
    return best[0], best[1], best_key[0]
