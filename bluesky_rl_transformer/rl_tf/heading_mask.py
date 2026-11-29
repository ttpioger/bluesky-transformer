"""Heading mask for restricted areas and the sector edge (2026-11-21).

The policy action a[0] in [-1, 1] commands the heading goal bearing + a[0] * goal_offset_deg (action_map "goal").
The mask looks along that heading from the own position. If a restricted area (or, with sector=True, the sector
edge) is nearer than dist_km on that line, the heading is blocked. Then the mask moves the command to the nearest
allowed offset of the grid -G, -G + step, ..., +G (G = goal_offset_deg). Equal distance: the side nearer to the
current heading. All grid offsets blocked: the offset with the largest free distance (fallback).
Only static geometry (areas, sector); other aircraft never block a heading. Speed is not changed.
No mask when the own aircraft is inside a (mask) area. Outside the sector, the sector edge does not block.
Near the goal: the block distance is min(dist_km, goal distance), so that an edge behind the goal (an area or the
sector edge less than dist_km beyond the goal) does not block the direct path to the goal.

Frame: own aircraft at the origin, x = nose, y = starboard, km (rl_tf/lidar.py). Angles in degrees, positive =
starboard. Offsets are relative to the goal bearing; goal_rel_deg = goal bearing minus own heading.
"""
from __future__ import annotations
import numpy as np
from .lidar import ray_segments, polygon_edges, points_in_polygon, inflate_polygon

MASK_KEYS = ["heading_mask", "mask_dist_km", "mask_step_deg", "mask_margin_km", "mask_sector", "mask_mode",
             "mask_intruders", "mask_intr_nm", "mask_intr_horizon_s", "mask_route", "mask_route_km",
             "mask_proj_penalty", "mask_fallback_penalty", "mask_fb2", "mask_fb2_dv_ms", "mask_route_cooldown",
             "mask_speed", "mask_route_escalate", "mask_route_progress",
             "mask_route_near", "mask_route_look_km",
             "mask_explore", "mask_critic", "mask_critic_log",
             "mask_route_obs", "mask_speed_floor", "mask_starboard", "mask_intent", "mask_near_nm", "mask_pref_nm", "mask_pref_req", "reward_goal",
             "mask_hold", "mask_area_goal", "mask_order", "mask_route_sector_km", "mask_tight", "mask_route_gap_km", "mask_route_budget", "mask_route_guard", "mask_deadend_km", "mask_route_oneway_km", "mask_wm", "mask_oneway_hold", "mask_goal_slow", "mask_oneway_wait", "mask_cross_share", "mask_sector_margin_km", "mask_cross_persist", "mask_oneway_slow", "mask_oneway_swap", "mask_oneway_orbit", "mask_look_s", "mask_look_deg", "mask_look_km", "mask_far_s", "mask_goal_cut", "mask_far_side", "mask_far_km", "mask_far_fb", "mask_via_s", "mask_near_floor_nm", "mask_via_plan", "mask_seg", "mask_route_urgent", "mask_via_soft_nm", "mask_via_speed", "mask_near_max", "mask_exit", "mask_via_side", "mask_trap_rules", "mask_trap_los_nm", "mask_relos_nm", "mask_route_levels", "mask_route_hyst", "mask_sector_back"]
MASK_DEFAULTS = dict(heading_mask=0, mask_dist_km=9.6, mask_step_deg=10.0, mask_margin_km=0.0, mask_sector=1,
                     mask_mode="ray", mask_intruders=0, mask_intr_nm=5.5, mask_intr_horizon_s=120.0,
                     mask_route=0, mask_route_km=5.0, mask_proj_penalty=0.0, mask_fallback_penalty=0.0,
                     mask_fb2=0, mask_fb2_dv_ms=10.0, mask_route_cooldown=0, mask_speed=0,
                     mask_route_escalate=0, mask_route_progress=0,
                     mask_route_near=0, mask_route_look_km=0.0,
                     mask_explore=0.0, mask_critic="", mask_critic_log=0,
                     mask_route_obs=0, mask_speed_floor=-1.0, mask_starboard=0.0, mask_intent=0, mask_near_nm=0.0, mask_pref_nm=0.0, mask_pref_req=0, reward_goal="obs",
                     mask_hold=0, mask_area_goal=0, mask_order=0, mask_route_sector_km=0.0, mask_tight=0, mask_route_gap_km=0.0, mask_route_budget=0.0, mask_route_guard=1, mask_deadend_km=0.0, mask_route_oneway_km=0.0, mask_wm="", mask_oneway_hold=0, mask_goal_slow=0, mask_oneway_wait=0, mask_cross_share=0.9, mask_sector_margin_km=0.0, mask_cross_persist=0, mask_oneway_slow=0, mask_oneway_swap=0, mask_oneway_orbit=0, mask_look_s=0.0, mask_look_deg=90.0, mask_look_km=0.0, mask_far_s=0.0, mask_goal_cut=0, mask_far_side=0, mask_far_km=0.0, mask_far_fb=0, mask_via_s=0.0, mask_near_floor_nm=0.0, mask_via_plan=0, mask_seg=0, mask_route_urgent=0.0, mask_via_soft_nm=0.0, mask_via_speed=0, mask_near_max=0, mask_exit=0, mask_via_side=0, mask_trap_rules=0, mask_trap_los_nm=5.0, mask_relos_nm=0.0, mask_route_levels=4, mask_route_hyst=0.0, mask_sector_back=0)
# Hail Mary (2026-11-25, MA diagnosis on 13 / 17 with claude_tools/hm_diag.py):
# mask_hold: commitment. Diagnosis: in 76 of 77 losses of separation both aircraft saw the conflict 70-130 s before,
#   but the policy request changed side at each decision and the mask moved the heading by the least angle each time,
#   so no lateral distance built up (the predicted separation fell at each decision until no heading was free). Also:
#   with the route point behind the aircraft, the mask commanded a left and a right U-turn in turn and the aircraft
#   flew straight into a dead end. With mask_hold, a heading that the mask chose (1: when traffic blocked the request,
#   or the turn is larger than HOLD_BIG_DEG; 2: also when the request was free but marginal; 3: at every correction) stays the commanded heading (absolute) while it
#   is free, until the turn is complete and the reference bearing is free with the preferred separation.
# mask_intent 2: the other controlled aircraft are predicted along their full commanded heading (not clipped to
#   d_heading), the trap fallback uses these tracks too, and a track ends at the goal of that aircraft (it is deleted).
# mask_area_goal: (a) a path that reaches the goal capture circle is free from there on; (b) an area that holds the
#   goal deeper than GOAL_DEEP_KM is left out for this aircraft (the entry cannot be avoided; the leaders reach
#   100 % of the goals); a goal less deep, or within GOAL_NEAR_KM outside an area, gets an approach point on the
#   open side; (c) inside an area the mask and the route stay on for the other areas (before: mask off).
# mask_order 1: the aircraft with fewer statically free headings decide later (the others plan around them first).
# mask_route_sector_km: the route keeps this distance from the sector edge. Diagnosis: 59 of 59 losses of separation
#   (13 / 17, 1200 episodes) happened within 10 km of an area, most of them head-on in a passage 10-15 km wide between
#   two areas or between an area and the sector edge, where two aircraft cannot pass. A larger mask_route_km closes
#   the passages between areas (width < 1.8 x margin); this flag closes those along the sector edge.
# mask_route_gap_km (W): the route does not use a passage narrower than W: the zone within W / 2 of two areas, or
#   within W / 2 of an area and of the sector edge, is one more obstacle for the route planner (not for the mask and
#   not in the observation). A zone that holds the aircraft or its goal is left out; if no path is found with the
#   zones, the route is planned without them. Test of 2026-11-25 (13 / 17): a route margin of 12 km cut the
#   intrusions by 40-60 % but added area entries and goal misses, because it also moves every corner pass outward.
# mask_route_budget (f): the route must fit in the time that is left. Diagnosis (seed 17, 2026-11-25): 7 of 32 goal
#   misses had the route on for the whole flight: the planner (margin 5 km) closes gaps narrower than 9 km and sent the
#   aircraft around a whole group of areas (more than 450 km), so the flight ended at the 3000 s limit. With f > 0 the
#   planner tries, in this order: passages closed (mask_route_gap_km), margin, margin / 2, margin / 4, and takes the
#   first plan whose length is at most f x (time left x ground speed). An aircraft never goes back to an earlier
#   option in the same flight (no alternation between two routes).
# mask_route_guard: what the route progress guard does. 1 (default, as before): the route goes off for the rest of the
#   flight. 0: no guard. 2: the route goes to its next option (margin, margin / 2, margin / 4; see mask_route_budget)
#   with a new progress window, and goes off only after the last option. Diagnosis (13 / 17): the route was off before
#   about half of the dead-end events (area entry or sector exit with no free heading in the full circle).
# mask_deadend_km (L): a heading is statically free only if, in addition to the block-distance test, its path is free
#   for L km or a full-rate turning circle is free after the next decision interval (the aircraft can still turn
#   back). Diagnosis: dead ends between two areas or between an area and the sector edge; the 9.6 km test sees them
#   too late to turn (a U-turn needs about 11 km). If no heading passes, the trap fallback works as before.
# mask_route_oneway_km (W), MA: one-way rule for narrow passages (the zones of mask_route_gap_km, but closed only when
#   needed). Each aircraft publishes, for each passage on its planned path, when it enters and leaves it and in which
#   direction. If two aircraft would use one passage in opposite directions at the same time (ONEWAY_BUFFER_S), one
#   has priority: the aircraft inside the passage, else the one that enters first (same time: lower callsign). The
#   other one plans its route with this passage closed, if that route is not longer than 2 x its route + 50 km (and
#   fits in the route budget); it keeps this choice while the first aircraft still claims the passage.
#   mask_oneway_hold N (> 0): a passage that an aircraft left to another one stays closed for it for N decisions, and
#   an aircraft starts at most ONEWAY_MAX_YIELDS such detours per flight. Diagnosis (13 / 17): in dense scenarios an
#   aircraft changed between its route and the detour many times (up to 200 route changes) and missed its goal.
# mask_area_goal 2: also the last resort for a goal that cannot be reached in the time left (the areas form a closed
#   barrier, the way around is longer than CROSS_SHARE x the distance the aircraft can still fly): the areas on the
#   straight line to the goal are left out for this aircraft. The flight is not clean in both cases (goal missed or
#   area entry); goal reached ranks above area entries, and the leaders reach 100 % of the goals.
# mask_goal_slow 1: within GOAL_SLOW_KM of the goal, with the goal more than GOAL_SLOW_DEG off the nose, the speed
#   action is -1 (slower = smaller turn radius). Diagnosis: 4 of 29 goal misses (13 / 17) circled the goal at 5-7 km
#   for up to 1900 s: at 166 m/s the turn radius (6.0 km) is larger than the capture radius (5 km).
#   mask_oneway_wait N (> 0): an aircraft that must leave a passage to another one, but has no other route, waits:
#   the passage is an obstacle for its mask (it cannot enter) until the other aircraft does not claim the passage
#   any more; at most N decisions per flight. Diagnosis (13 / 17, candidate set): 14 of the 15 LoS left were inside
#   a passage, with one aircraft that had to yield and had no other route.
#   mask_oneway_wait < 0 (-N): as N, but in a trap (no free heading with the closed passage) the passage is open
#   again for that decision (grid 11: with N = 100 the wait made sector exits, 2 -> 14 flights on seed 13).
# mask_sector_margin_km: the mask keeps this distance from the sector edge (the edge moved inward), as mask_margin_km
#   does for the areas. Inside the margin band the real edge is used.
# mask_cross_persist N: mask_area_goal 2 crosses only after the "cannot reach" test held for N route plans in a row
#   (2 plans per decision). Grid 11: without it the test fired on short spikes of the route length and 9 clean
#   flights (flight time 1300-2400 s) entered areas.
# mask_oneway_slow 1: an aircraft that must leave a passage to another one and has no other route sends the speed
#   action -1 (it arrives later; test of 2026-11-25).
# mask_oneway_swap 1: an aircraft that must leave a passage to another one, but has no other route, asks that
#   aircraft to take another route; if it has one, the roles change (the aircraft with another route gives way).
#   If it has none either, the first rule stays. Diagnosis: 14 of 15 LoS left (13 / 17) had a yielding aircraft
#   with no other route.
# mask_oneway_orbit N: an aircraft that must leave a passage to another one, has no other route and is 80-500 s
#   before the passage flies one full turn (ORBIT_STEPS decisions, request = 60 deg to starboard of its heading; the
#   mask still checks each heading), at most N times per flight. It then enters about 220 s later.
ORBIT_STEPS = 23
ONEWAY_MAX_YIELDS = 2
CROSS_SHARE = 0.9
GOAL_SLOW_KM = 15.0
GOAL_SLOW_DEG = 40.0
ONEWAY_BUFFER_S = 60.0
# mask_wm (file), MA: the shield predicts the other controlled aircraft with the learned predictor of rl_tf/wm_pred.py
#   (trained on factual MA flights; gate result in the handoff) in place of the commanded-heading track. Beyond the
#   horizon of the predictor: straight line with its last step. A track ends at the goal of that aircraft.
# mask_tight: in a trap (no candidate passes the block-distance test and the traffic test), first try the candidates
#   that pass a weaker static test: the path of the next decision interval is free and, after it, one of the two
#   full-rate turning circles is free (the aircraft can still turn away). The block distance (9.6 km) is a comfort
#   rule; the turning circle is the safety rule. In a passage 10-15 km wide, two aircraft can then move to opposite
#   sides and pass. 1: before the full-circle fallback; 2: after its first rule (free heading in the full circle).
TIGHT_T_S = 10.0          # decision interval used by the turning-circle test
HOLD_TURN_DEG = 20.0      # the turn toward the committed heading is complete within this angle
HOLD_BIG_DEG = 60.0       # a mask correction with a turn larger than this is committed (U-turn direction)
HOLD_MAX = 18             # decisions; then the commitment ends and the mask chooses again
CAP_KM = 4.6              # goal capture radius used by the path check (competition: 5.0 km, sampled each second)
ROUTE_URGENT_DEG = 30.0   # mask_route_urgent: request limit around the route reference (deg)
GOAL_DEEP_KM = 3.5        # goal deeper than this inside an area: the area is left out for this aircraft
GOAL_NEAR_KM = 1.5        # goal nearer than this to an area (outside): approach point moved to this distance
# reward_goal (2026-11-24): "obs" = reward terms use the observed goal (route point while --mask-route-obs is on;
# default, as all route models were trained); "real" = the real goal.
# mask_pref_nm (2026-11-24): > 0 = among the free headings, prefer the nearest one with predicted separation >=
# this (NM); blocking stays at mask_intr_nm. Diagnosis (SA exact, 13/17): 17 / 25 later LoS come after a trap that
# follows a series of minimal corrections (6-7 per minute). mask_pref_req = 1: also move a free but marginal request
# (separation < mask_pref_nm) to the nearest preferred heading, if one exists.
# mask_near_nm (2026-11-24): > 0 = aircraft already nearer than mask_intr_nm stay in the traffic check with their own
# threshold min(mask_near_nm, 0.98 x current distance) (before: left out). Diagnosis (SA, 13/17): later LoS about 10 s
# after the start, from aircraft that start between 5.0 and 5.5 NM (not a start conflict, but ignored by the mask).
# mask_intent (2026-11-24, MA): intent sharing. The other controlled aircraft are predicted along their latest
# commanded heading (turn toward it at their turn rate, then straight), not along their current velocity. Scripted
# aircraft (SA intruders) have no commanded heading: straight line as before.
# mask_starboard (2026-11-24): right-hand rule in the mask choice: a free heading to port (left of the request) must be
# this many degrees nearer to the request than one to starboard. Diagnosis (MA, 13/17): 76 % of the later LoS were
# head-on between our own aircraft on routes; mirror-image escapes kept them on collision course.
# mask_speed_floor (2026-11-24, test): the speed action is at least this value (-1 = off); fb2 speed in traps wins.
# mask_route_obs (2026-11-24): the policy observes the route point as its goal while the route is active (see
# FlightEnv._route_obs). Without it the observation and the action reference disagree.
# mask_critic (2026-11-24): file of a learned safety critic (rl_tf/safety_critic.py); when the request is blocked, the
# allowed heading with the lowest predicted risk (+ alpha x distance to the request) is executed. Hard rules unchanged.
# mask_explore (data collection): probability of a random allowed heading when the request is blocked.
# mask_critic_log: keep the critic features of each executed heading (env._critic_log).
# mask_route_near (2026-11-23): start or goal inside an area grown by the margin: plan anyway; the path edges that
# touch the start or the goal are checked against the real areas (before: the planner gave up -> no route).
# mask_route_look_km (2026-11-23): pure-pursuit look-ahead along the route (0 = route.LOOKAHEAD_KM = 10 km). The A320
# turn radius is ~11 km at 230 m/s and 25 deg bank, so a 10 km look-ahead can make the aircraft loop.
# mask_route_progress (2026-11-23, test time): the route progress guard measures the remaining length of the planned
# path, not the straight goal distance. Diagnosis (13 / 17): in most goal-missed flights the guard fired after exactly
# 60 decisions while the aircraft followed a correct detour around a group of areas (straight distance not falling).
# mask_route_escalate (2026-11-23, test time): when the progress guard fires, re-plan with a wider margin
# (mask_route_km x 2, then x 3) before the route goes off. Video SA seed 73 (cooldown on): the route led into a narrow
# gap between areas that the mask blocks (block distance 9.6 km > route margin 3 km); the aircraft circled there.
# mask_route_cooldown (2026-11-23, test time): decisions the route stays off after the progress guard fires; then it
# comes back with a fresh progress window. 0 = off for the rest of the flight (before). Diagnosis (lrd_avg5 + shield,
# seeds 7 / 11): the route was off in 100 % of the flights that missed the goal (video SA seed 73: a traffic delay
# early on switched the route off; later the aircraft circled behind a thin area until the time limit).
# mask_speed (2026-11-23, test time, arc mode with intruders): when traffic (not the static geometry) blocks the
# requested heading, first test the own speed -dv / +dv (dv = mask_fb2_dv_ms); if one makes the request free, keep the
# heading and send that speed action for this decision (video SA seed 31: late conflict near the goal).
# mask_fallback_penalty (2026-11-22, training): <= 0, reward per decision where all candidate headings are blocked
# (mask fallback = the aircraft is trapped). 90 % of the area entries and later intrusions came after a fallback.
# mask_proj_penalty (2026-11-22, shield distillation, training): <= 0, reward per decision that the mask corrects,
# times |executed - requested offset| / goal_offset_deg (a 90 degree correction costs the full value). With
# --mask-learn policy the policy learns to request safe headings itself, so that the mask is needed less.
# mask_fb2 (2026-11-23, test time, arc mode): better trap fallback. Diagnosis (SA, lrd_avg5 + arcI + route3, seeds 7
# and 11): 91-95 % of the flights with a later intrusion had a mask fallback. In a trap (no candidate within +-G free),
# fb2 searches the full circle, tests the own speed - dv, + 0 and + dv (speed action -1, 0, +1 for this decision) and
# also counts aircraft already nearer than mask_intr_nm, from FB2_NEAR_T0_S on (the heading that opens the distance).
# mask_route (2026-11-22, test time, rl_tf/route.py): the reference bearing of action_map "goal" is the bearing to
# the next point of the shortest path around the areas grown by mask_route_km (not the goal bearing). Works with or
# without heading_mask; with the mask, the mask uses the same reference.
# mask_intruders (2026-11-21, arc mode only): a candidate is also blocked if its predicted path comes nearer than
# mask_intr_nm to the constant-velocity track of another aircraft within mask_intr_horizon_s. Aircraft already
# nearer than mask_intr_nm at the decision do not block (that conflict exists already). If no candidate is free of
# both: the statically free candidate with the largest separation, else the longest static free path (fallback).
# mask_mode (2026-11-21): "ray" = the straight line along the target heading (first version).
# "arc" = the predicted flight path: start on the current heading, turn at the BlueSky turn rate
# (g * tan(bank) / TAS) toward the target heading, then straight. A candidate is blocked if this path enters a mask
# area or leaves the sector within the block distance. Fallback: the longest free path. Sampling: ARC_DT_S seconds.
ARC_DT_S = 2.0
ARC_FALLBACK_FACTOR = 3.0                              # fallback ranks the free path up to this times the distance


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def mask_geometry(zones, sector, margin_km=0.0, use_sector=True):
    """Edges for the mask from the polygons of one observation (own frame, km).
    Returns None if the own aircraft is inside a mask area (no mask), else (p, q) of all blocking edges."""
    polys = [np.asarray(z, dtype=np.float64).reshape(-1, 2) for z in zones]
    polys = [inflate_polygon(v, margin_km) if margin_km > 0.0 else v for v in polys if len(v) >= 3]
    origin = np.zeros((1, 2))
    if any(points_in_polygon(origin, v)[0] for v in polys):
        return None
    if use_sector and sector is not None:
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


def wrap_deg(x):
    return _wrap(x)


def add_mask_args(p, from_checkpoint=False):
    """The mask flags. from_checkpoint (evaluation): default None = the value saved in the model checkpoint."""
    d = (lambda k: None) if from_checkpoint else (lambda k: MASK_DEFAULTS[k])
    src = " Default: the value in the checkpoint." if from_checkpoint else ""
    p.add_argument("--heading-mask", type=int, choices=[0, 1], default=d("heading_mask"),
                   help="1: heading mask for restricted areas and the sector edge (action_map goal; rl_tf/heading_mask.py)."
                        + src)
    p.add_argument("--mask-dist-km", type=float, default=d("mask_dist_km"),
                   help=f"Blocked heading: an area or the sector edge nearer than this on the heading line "
                        f"(default {MASK_DEFAULTS['mask_dist_km']} km, about 2 A320 turn radii)." + src)
    p.add_argument("--mask-step-deg", type=float, default=d("mask_step_deg"),
                   help=f"Grid of candidate offsets (default {MASK_DEFAULTS['mask_step_deg']:g} deg)." + src)
    p.add_argument("--mask-margin-km", type=float, default=d("mask_margin_km"),
                   help="The mask sees each area grown by this margin (default 0 = the real polygons)." + src)
    p.add_argument("--mask-sector", type=int, choices=[0, 1], default=d("mask_sector"),
                   help="1: the sector edge also blocks a heading (default 1)." + src)
    p.add_argument("--mask-intruders", type=int, choices=[0, 1], default=d("mask_intruders"),
                   help="Arc mode: 1 = other aircraft (constant velocity) also block a heading." + src)
    p.add_argument("--mask-intr-nm", type=float, default=d("mask_intr_nm"),
                   help=f"Least predicted separation (default {MASK_DEFAULTS['mask_intr_nm']} NM)." + src)
    p.add_argument("--mask-intr-horizon-s", type=float, default=d("mask_intr_horizon_s"),
                   help=f"Prediction horizon (default {MASK_DEFAULTS['mask_intr_horizon_s']:g} s)." + src)
    p.add_argument("--mask-route", type=int, choices=[0, 1], default=d("mask_route"),
                   help="1: fly around the restricted areas: reference bearing = next point of the shortest "
                        "area-free path (rl_tf/route.py; action_map goal)." + src)
    p.add_argument("--mask-route-km", type=float, default=d("mask_route_km"),
                   help=f"Margin of the route around each area (default {MASK_DEFAULTS['mask_route_km']:g} km)." + src)
    p.add_argument("--mask-proj-penalty", type=float, default=d("mask_proj_penalty"),
                   help="<= 0 (training, shield distillation): reward per mask correction, times the corrected angle / "
                        "goal_offset_deg. 0 = off." + src)
    p.add_argument("--mask-fallback-penalty", type=float, default=d("mask_fallback_penalty"),
                   help="<= 0 (training): reward per decision where the mask finds no free heading (trapped). 0 = off."
                        + src)
    p.add_argument("--mask-fb2", type=int, choices=[0, 1], default=d("mask_fb2"),
                   help="Arc mode: 1 = trap fallback over the full circle with a speed change (test time)." + src)
    p.add_argument("--mask-fb2-dv-ms", type=float, default=d("mask_fb2_dv_ms"),
                   help=f"Speed change tested by fb2 (default {MASK_DEFAULTS['mask_fb2_dv_ms']:g} m/s)." + src)
    p.add_argument("--mask-route-cooldown", type=int, default=d("mask_route_cooldown"),
                   help="Decisions the route stays off after the progress guard (0 = rest of the flight)." + src)
    p.add_argument("--reward-goal", choices=["obs", "real"], default=d("reward_goal"),
                   help="Reward terms use the observed goal (obs, default) or the real goal (real)." + src)
    p.add_argument("--mask-pref-nm", type=float, default=d("mask_pref_nm"),
                   help="> 0: prefer free headings with predicted separation >= this (NM)." + src)
    p.add_argument("--mask-pref-req", type=int, choices=[0, 1], default=d("mask_pref_req"),
                   help="1: also move a free but marginal request to the nearest preferred heading." + src)
    p.add_argument("--mask-near-nm", type=float, default=d("mask_near_nm"),
                   help="> 0: keep aircraft already inside mask_intr_nm in the check with this threshold (NM)." + src)
    p.add_argument("--mask-hold", type=int, choices=[0, 1, 2, 3], default=d("mask_hold"),
                   help="Commitment: keep a heading the mask chose while it is free (1: traffic blocked the request, or a "
                        "large turn; 2: also a marginal request; 3: every correction)." + src)
    p.add_argument("--mask-oneway-hold", type=int, default=d("mask_oneway_hold"),
                   help="One-way rule: decisions a left passage stays closed for the aircraft (0 = no memory)." + src)
    p.add_argument("--mask-oneway-wait", type=int, default=d("mask_oneway_wait"),
                   help="One-way rule: most decisions per flight an aircraft waits outside a passage (0 = off)." + src)
    p.add_argument("--mask-cross-share", type=float, default=d("mask_cross_share"),
                   help="mask_area_goal 2: cross when the shortest route is longer than this share of the distance the "
                        "aircraft can still fly (default 0.9; grid 9: 0.9 crossed flights that were clean)." + src)
    p.add_argument("--mask-sector-margin-km", type=float, default=d("mask_sector_margin_km"),
                   help="The mask sees the sector edge moved inward by this margin (km); 0 = the real edge." + src)
    p.add_argument("--mask-cross-persist", type=int, default=d("mask_cross_persist"),
                   help="mask_area_goal 2: route plans in a row with the cannot-reach test true before the crossing." + src)
    p.add_argument("--mask-oneway-slow", type=int, choices=[0, 1], default=d("mask_oneway_slow"),
                   help="One-way rule: 1 = slow down when the aircraft must yield and has no other route." + src)
    p.add_argument("--mask-oneway-swap", type=int, choices=[0, 1], default=d("mask_oneway_swap"),
                   help="One-way rule: 1 = the aircraft with priority gives way if the other one has no other route." + src)
    p.add_argument("--mask-oneway-orbit", type=int, default=d("mask_oneway_orbit"),
                   help="One-way rule: full turns per flight before a passage when the aircraft must yield (0 = off)." + src)
    p.add_argument("--mask-goal-slow", type=int, choices=[0, 1], default=d("mask_goal_slow"),
                   help="1: slow down near the goal when the goal is far off the nose (no circling around the goal)." + src)
    p.add_argument("--mask-area-goal", type=int, choices=[0, 1, 2], default=d("mask_area_goal"),
                   help="1: goal capture ends the path check; areas that hold the goal; mask stays on inside an area." + src)
    p.add_argument("--mask-route-sector-km", type=float, default=d("mask_route_sector_km"),
                   help="Route: least distance of a route node from the sector edge (km); 0 = off." + src)
    p.add_argument("--mask-route-gap-km", type=float, default=d("mask_route_gap_km"),
                   help="Route: passages narrower than this (km) are closed for the route planner; 0 = off." + src)
    p.add_argument("--mask-route-budget", type=float, default=d("mask_route_budget"),
                   help="Route: share of the remaining flight distance a plan may use (0 = off); see heading_mask.py." + src)
    p.add_argument("--mask-route-guard", type=int, choices=[0, 1, 2], default=d("mask_route_guard"),
                   help="Route progress guard: 1 = route off for good (default), 0 = no guard, 2 = next route option." + src)
    p.add_argument("--mask-deadend-km", type=float, default=d("mask_deadend_km"),
                   help="Dead-end test: free path of this length or a free turning circle (0 = off; at most 28)." + src)
    p.add_argument("--mask-route-oneway-km", type=float, default=d("mask_route_oneway_km"),
                   help="MA one-way rule for passages narrower than this (km); 0 = off." + src)
    p.add_argument("--mask-wm", type=str, default=d("mask_wm"),
                   help="MA: file of the learned traffic predictor (rl_tf/wm_pred.py) for the shield." + src)
    p.add_argument("--mask-tight", type=int, choices=[0, 1, 2, 3], default=d("mask_tight"),
                   help="Trap: try headings that keep a free turning circle (weaker static test) before the fallback. "
                        "3 (2026-11-26) = as 2, but the weaker test holds for the areas only: the path must stay "
                        "in the sector over --mask-dist-km (no sector exit)." + src)
    p.add_argument("--mask-look-s", type=float, default=d("mask_look_s"),
                   help="Two-step look-ahead (s): prefer headings that, after this time, still have a free heading (0 = off)." + src)
    p.add_argument("--mask-look-deg", type=float, default=d("mask_look_deg"),
                   help="Look-ahead: the escape heading lies within +- this angle of the reference bearing (180 = any)." + src)
    p.add_argument("--mask-look-km", type=float, default=d("mask_look_km"),
                   help="Look-ahead: free path length of the escape heading (km); 0 = --mask-dist-km." + src)
    p.add_argument("--mask-far-s", type=float, default=d("mask_far_s"),
                   help="SA (2026-11-25): soft long horizon (s). Among the allowed headings, prefer those that keep "
                        "the separation over this time (constant-velocity prediction); 0 = off." + src)
    p.add_argument("--mask-goal-cut", type=int, choices=[0, 1, 2], default=d("mask_goal_cut"),
                   help="Traffic prediction ends when the path enters the goal circle: 1 = long horizon only, "
                        "2 = also the normal horizon." + src)
    p.add_argument("--mask-far-km", type=float, default=d("mask_far_km"),
                   help="Long horizon: when the request has a far conflict, prefer headings whose path is also free "
                        "of the areas / sector for this length (km); 0 = off." + src)
    p.add_argument("--mask-far-fb", type=int, choices=[0, 1], default=d("mask_far_fb"),
                   help="Long horizon in the trap fallback (fb2): 1 = among the free headings of the full circle, "
                        "prefer those without a far conflict." + src)
    p.add_argument("--mask-via-s", type=float, default=d("mask_via_s"),
                   help="SA (2026-11-25): survival rollout (s). Prefer headings from which the shield alone (keep the "
                        "heading, else the nearest free heading, every 10 s) finds a free heading at each step over "
                        "this time; 0 = off." + src)
    p.add_argument("--mask-via-plan", type=int, choices=[0, 1, 2], default=d("mask_via_plan"),
                   help="With --mask-via-s: 1 = when no heading within the offset range passes the rollout, continue "
                        "the plan of the last decision (headings within +-90 deg of the last target heading, full "
                        "circle); 2 = also, during a projection sequence, the heading nearest to the last target "
                        "heading (not to the request)." + src)
    p.add_argument("--mask-route-urgent", type=float, default=d("mask_route_urgent"),
                   help="Route (2026-11-26): when the remaining path length is more than this share of the distance "
                        "the aircraft can still fly, the request is limited to +-ROUTE_URGENT_DEG around the route "
                        "reference (no wandering when time is short); 0 = off." + src)
    p.add_argument("--mask-via-soft-nm", type=float, default=d("mask_via_soft_nm"),
                   help="With --mask-via-s (2026-11-26): when no heading passes the rollout, prefer the headings that "
                        "pass a second rollout with this smaller separation (NM, for example 5.15); 0 = off." + src)
    p.add_argument("--mask-via-speed", type=int, choices=[0, 1], default=d("mask_via_speed"),
                   help="With --mask-via-s (2026-11-26, rule P1): when no heading passes the rollout, test the rollout "
                        "with a deceleration, then an acceleration; if a heading passes, fly it with that speed action "
                        "and hold the speed for VIA_SPEED_HOLD decisions." + src)
    p.add_argument("--mask-near-max", type=int, choices=[0, 1], default=d("mask_near_max"),
                   help="Rule P2 (2026-11-26): while an aircraft is inside the mask distance (but not in LoS) and "
                        "closes, fly the statically free heading and speed with the largest predicted least distance "
                        "to it (full circle)." + src)
    p.add_argument("--mask-exit", type=int, choices=[0, 1], default=d("mask_exit"),
                   help="Rule P7 (2026-11-26): inside an area that does not hold the goal, fly the shortest way out "
                        "that enters no other area and stays in the sector." + src)
    p.add_argument("--mask-via-side", type=int, choices=[0, 1], default=d("mask_via_side"),
                   help="Rule P3 (2026-11-26), with --mask-via-s: when the request is not allowed and the current "
                        "heading is on one side of the request, choose among the headings that pass the rollout "
                        "on that side first (no side change for the look-ahead tier)." + src)
    p.add_argument("--mask-route-levels", type=int, default=d("mask_route_levels"),
                   help="Route options of the budget rule (port of the MA flag, 2026-11-26): 4 = margin, / 2, / 4 "
                        "(default); 5 adds / 8; 6 adds / 16. A smaller margin is tried only when the plans of the "
                        "options before do not fit in the time left." + src)
    p.add_argument("--mask-route-hyst", type=float, default=d("mask_route_hyst"),
                   help="A route plan fits only if it is not longer than this value x the last plan + 20 km (0 = off)." + src)
    p.add_argument("--mask-trap-rules", type=int, choices=[0, 2, 6], default=d("mask_trap_rules"),
                   help="Rule I1 (2026-11-26, SA port of the MA trap rule 2, with --mask-fb2 1): 2 = in the trap "
                        "fallback a loss of separation is worse than an area entry or a sector exit (a separated "
                        "heading that is not statically free comes before a statically free heading with a "
                        "predicted loss of separation); 6 = as 2, but an area entry only: a heading that "
                        "leaves the sector is not accepted." + src)
    p.add_argument("--mask-sector-back", type=int, choices=[0, 1], default=d("mask_sector_back"),
                   help="2026-11-26: 1 = while the own aircraft is outside the sector, the request of the policy is "
                        "replaced by the goal (or route) direction; the mask then acts on this request." + src)
    p.add_argument("--mask-trap-los-nm", type=float, default=d("mask_trap_los_nm"),
                   help="--mask-trap-rules 2: a statically free heading with a predicted distance of at least this "
                        "value (NM) ranks before an area entry." + src)
    p.add_argument("--mask-relos-nm", type=float, default=d("mask_relos_nm"),
                   help="Rule I2 (2026-11-26): after a loss of separation with an aircraft (also at the start), until "
                        "the distance to it is above this value (NM, for example 6.0): fly the heading and speed "
                        "that do not enter the loss of separation again and leave this distance soonest. 0 = off." + src)
    p.add_argument("--mask-seg", type=int, choices=[0, 1], default=d("mask_seg"),
                   help="Arc mode (2026-11-25): 1 = the static path test also tests the path segments between the "
                        "sample points against the area edges (no clipped corner between two samples)." + src)
    p.add_argument("--mask-near-floor-nm", type=float, default=d("mask_near_floor_nm"),
                   help="With --mask-near-nm: least threshold (NM) for an aircraft that is already inside the mask "
                        "distance (for example 5.03 = just above the loss-of-separation distance); 0 = off." + src)
    p.add_argument("--mask-far-side", type=int, choices=[0, 1], default=d("mask_far_side"),
                   help="Long horizon: 1 = when the request is not allowed, the heading nearest to the current "
                        "heading (no side change at each decision)." + src)
    p.add_argument("--mask-order", type=int, choices=[0, 1], default=d("mask_order"),
                   help="MA: 1 = aircraft with fewer statically free headings decide later." + src)
    p.add_argument("--mask-intent", type=int, choices=[0, 1, 2], default=d("mask_intent"),
                   help="MA: predict the other controlled aircraft along their commanded heading (intent sharing)." + src)
    p.add_argument("--mask-starboard", type=float, default=d("mask_starboard"),
                   help="Right-hand rule: extra degrees charged to free headings on the port side of the request (0 = off)." + src)
    p.add_argument("--mask-speed-floor", type=float, default=d("mask_speed_floor"),
                   help="Speed action at least this value (-1 = off); fb2 speed in traps wins." + src)
    p.add_argument("--mask-route-obs", type=int, choices=[0, 1, 2], default=d("mask_route_obs"),
                   help="1 = the policy sees the route point as its goal while the route is active; 2 = same direction, at the "
                        "remaining path length." + src)
    p.add_argument("--mask-critic", type=str, default=d("mask_critic"),
                   help="Learned safety critic file: ranks the allowed headings when the request is blocked." + src)
    p.add_argument("--mask-explore", type=float, default=d("mask_explore"),
                   help="Data collection: probability of a random allowed heading when the request is blocked." + src)
    p.add_argument("--mask-critic-log", type=int, choices=[0, 1], default=d("mask_critic_log"),
                   help="Data collection: log critic features of the executed headings." + src)
    p.add_argument("--mask-route-near", type=int, choices=[0, 1], default=d("mask_route_near"),
                   help="1 = plan the route also when the start or goal is near an area (real areas for those edges)." + src)
    p.add_argument("--mask-route-look-km", type=float, default=d("mask_route_look_km"),
                   help="Route look-ahead distance (km); 0 = 10 km." + src)
    p.add_argument("--mask-route-progress", type=int, choices=[0, 1], default=d("mask_route_progress"),
                   help="1 = the route progress guard uses the remaining path length (not the straight goal distance)." + src)
    p.add_argument("--mask-route-escalate", type=int, choices=[0, 1], default=d("mask_route_escalate"),
                   help="1 = on a progress-guard event, re-plan the route with margin x2, then x3, before it goes off." + src)
    p.add_argument("--mask-speed", type=int, choices=[0, 1], default=d("mask_speed"),
                   help="Arc mode, intruders: 1 = try a speed change before turning away from traffic." + src)
    p.add_argument("--mask-mode", choices=["ray", "arc"], default=d("mask_mode"),
                   help="ray: straight line along the target heading (default). arc: predicted flight path with "
                        "the BlueSky turn rate from the current heading." + src)


def mask_overrides(args):
    """Mask flags given on the command line (evaluation): {key: value}, without the None values."""
    return {k: getattr(args, k) for k in MASK_KEYS if getattr(args, k, None) is not None}


def mask_polys(zones, sector, margin_km=0.0, use_sector=True, keep_inside=False, cap=None, sector_margin_km=0.0):
    """Arc mode: (areas, sector or None) from the polygons of one observation, or None if the own aircraft is inside
    a mask area (no mask). The sector is None when it does not block (off, or the own aircraft is outside it).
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
    if use_sector and sector is not None:
        s = np.asarray(sector, dtype=np.float64).reshape(-1, 2)
        if len(s) >= 3 and points_in_polygon(origin, s)[0]:
            sec = s
            if sector_margin_km > 0.0:                 # the edge moved inward (2026-11-25); inside the band: real edge
                from shapely.geometry import Polygon
                gsh = Polygon(s).buffer(-float(sector_margin_km), join_style="mitre")
                if not gsh.is_empty and gsh.geom_type == "Polygon":
                    s2 = np.asarray(gsh.exterior.coords, dtype=np.float64)[:-1]
                    if points_in_polygon(origin, s2)[0]:
                        sec = s2
    return (polys, sec) if cap is None else (polys, sec, cap)


SEG_ON = [False]             # mask_seg: set by the environment before each decision (one process per evaluation)


def seg_cross(a, b, areas):
    """[N] bool: the segment a[n] -> b[n] crosses an edge of one of the polygons (proper crossing)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    hit = np.zeros(len(a), dtype=bool)
    lo_s, hi_s = np.minimum(a, b), np.maximum(a, b)
    for v in areas:
        p = np.asarray(v, dtype=np.float64).reshape(-1, 2)
        if len(p) < 3:
            continue
        sel = np.flatnonzero((hi_s >= p.min(axis=0)).all(axis=1) & (lo_s <= p.max(axis=0)).all(axis=1))
        if len(sel) == 0:                              # no segment near this area (bounding boxes)
            continue
        a_, ab = a[sel], b[sel] - a[sel]
        q = np.roll(p, -1, axis=0)
        e = q - p                                                              # [E, 2]
        ap = a_[:, None, :] - p[None]                                          # [N, E, 2]
        bp = b[sel][:, None, :] - p[None]
        d1 = e[None, :, 0] * ap[..., 1] - e[None, :, 1] * ap[..., 0]           # side of a, b for the edge
        d2 = e[None, :, 0] * bp[..., 1] - e[None, :, 1] * bp[..., 0]
        qa = q[None] - a_[:, None, :]
        d3 = -(ab[:, None, 0] * ap[..., 1] - ab[:, None, 1] * ap[..., 0])      # side of p, q for the segment
        d4 = ab[:, None, 0] * qa[..., 1] - ab[:, None, 1] * qa[..., 0]
        hit[sel] |= ((d1 * d2 < 0.0) & (d3 * d4 < 0.0)).any(axis=1)
    return hit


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
    if SEG_ON[0] and len(areas):                       # mask_seg: the segment to each point crosses an area edge
        bad |= seg_cross(np.concatenate([np.zeros((C, 1, 2)), pts[:, :-1]], axis=1).reshape(-1, 2), flat, areas)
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
        if intr.get("near_floor_km", 0.0) > 0.0:       # 2026-11-25 (hail-mary-sa): never below the LoS distance + margin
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
    if intr.get("cap") is not None:                    # mask_goal_cut: the flight ends in the goal circle
        gx, gy, gr = intr["cap"]
        done = np.maximum.accumulate(np.hypot(pts[..., 0] - gx, pts[..., 1] - gy) < gr, axis=1)
        d = np.where(done[:, :, None], np.inf, d)
    return d.min(axis=(1, 2))


LOOK_STATS = dict(dec=0, req_unsafe=0, changed=0, none_safe=0)   # mask_look_s counters (2026-11-25)
FAR_STATS = dict(dec=0, req_unsafe=0, changed=0)       # mask_far_s counters
LOOK_REF_KM = 50.0                                     # reference point distance when the goal is far / not given


def escape_ok(geo, goal_rel_deg, target_rel_deg, speed_ms, turn_rate_dps, intr, look_s, dist_km, goal_km,
              step_deg, look_deg, look_km=0.0):
    """mask_look_s (2026-11-25): two-step look-ahead. Per target heading [C]: fly the arc for look_s seconds; from
    that position and heading, is there one heading within +-look_deg of the reference bearing whose path is free of
    the areas / sector for dist_km and keeps separation >= sep_km from the constant-velocity aircraft over the
    horizon? Returns [C] bool."""
    tgt = _wrap(np.atleast_1d(np.asarray(target_rel_deg, dtype=np.float64)))
    C = len(tgt)
    pts, _ = arc_paths(tgt, speed_ms, turn_rate_dps, speed_ms * look_s / 1000.0)
    p1 = pts[:, -1, :]                                 # [C, 2] own frame, km
    t1 = ARC_DT_S * pts.shape[1]
    h1 = np.sign(tgt) * np.minimum(turn_rate_dps * t1, np.abs(tgt))   # heading at look_s (deg, own frame)
    gk = float(goal_km) if np.isfinite(goal_km) else LOOK_REF_KM
    gk = min(gk, LOOK_REF_KM) if np.isfinite(goal_km) and goal_km > LOOK_REF_KM else gk
    gr = np.deg2rad(goal_rel_deg)
    ref = np.array([gk * np.cos(gr), gk * np.sin(gr)])
    rel = ref[None, :] - p1
    ref_b = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))             # [C] reference bearing at p1
    dk0 = float(look_km) if look_km > 0.0 else float(dist_km)
    dk = min(dk0, max(float(np.hypot(rel[:, 0], rel[:, 1]).min()), 1.0)) if np.isfinite(goal_km) else dk0
    n = int(round(2.0 * float(look_deg) / float(step_deg)))
    offs = np.linspace(-float(look_deg), float(look_deg), n + 1)
    pos = vel = None
    if intr is not None:
        pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
        keep = np.hypot(pos[:, 0], pos[:, 1]) >= intr["sep_km"]
        pos, vel = pos[keep], vel[keep]
    L = max(dk, speed_ms * intr["horizon_s"] / 1000.0) if intr is not None else dk
    out = np.zeros(C, dtype=bool)
    for c in range(C):
        b = _wrap(ref_b[c] + offs - h1[c])             # target headings relative to the heading at p1
        q, s = arc_paths(b, speed_ms, turn_rate_dps, L)  # [B, P, 2] in the frame of p1
        a = np.deg2rad(h1[c])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = q @ R.T + p1[c]
        B, P = q.shape[:2]
        flat = q.reshape(-1, 2)
        bad = np.zeros(B * P, dtype=bool)
        for v in geo[0]:
            bad |= points_in_polygon(flat, v)
        if geo[1] is not None:
            bad |= ~points_in_polygon(flat, geo[1])
        bad = bad.reshape(B, P)
        if len(geo) > 2 and geo[2] is not None:
            gx, gy, grr = geo[2]
            bad &= ~np.maximum.accumulate(np.hypot(q[..., 0] - gx, q[..., 1] - gy) < grr, axis=1)
        ok = ~(bad & (s[None, :] <= dk)).any(axis=1)
        if ok.any() and pos is not None and len(pos):
            t = t1 + ARC_DT_S * np.arange(1, P + 1)
            sel = t <= t1 + intr["horizon_s"]
            other = pos[None, :, :] + vel[None, :, :] * t[sel][:, None, None] / 1000.0
            d = np.linalg.norm(q[:, sel][:, :, None, :] - other[None], axis=-1).min(axis=(1, 2))
            ok &= d >= intr["sep_km"]
        out[c] = bool(ok.any())
    return out


VIA_STEP_S = 10.0                                      # decision interval of the survival rollout
VIA_STATS = dict(calls=0, rollouts=0, req_bad=0, changed=0, none=0, soft=0, speed=0)
VIA_SPEED_STEPS = 8        # mask_via_speed: decisions with the speed action in the rollout
VIA_SPEED_DV_MS = 3.43     # speed change per decision (m/s; competition d_speed = 20 / 3 kt)
VIA_V_MIN, VIA_V_MAX = 135.0, 166.5   # speed range of the rollout (m/s)
VIA_SPEED_HOLD = 12        # decisions the speed is held after a speed action of this rule
NEAR_MAX_STATS = dict(dec=0)
EXIT_STATS = dict(dec=0)
ROUTE_HYST_KM = 20.0       # mask_route_hyst: allowed extra length of a new plan (km)
RELOS_STATS = dict(dec=0)  # mask_relos_nm: decisions of rule I2
FB2_LAST = dict(level=0)   # last choose_trap_fb2 call: 0 = free and separated, 1 = free with a conflict, 3 = no free heading
TRAP_LOS_KM = 5.0 * 1.852  # mask_trap_rules: a predicted distance below this is a loss of separation (5 NM)
SIDE_STATS = dict(dec=0)   # mask_via_side: decisions where the side rule removes a best-tier heading


def viable(geo, target_rel_deg, speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg=10.0, n_side=9, dv_ms=0.0):
    """mask_via_s (2026-11-25): survival rollout of the shield, per first target heading [C] (deg, own frame).
    Model: the own aircraft turns toward its desired heading at turn_rate_dps and flies at speed_ms; the other
    aircraft keep their velocity. Every VIA_STEP_S the desired heading stays if its predicted path is free (areas /
    sector for dist_km, separation >= sep_km over the horizon); else the free heading nearest to it (within
    +-n_side steps) becomes the desired heading. A rollout fails at the first step without a free heading.
    Returns [C] bool: True = no failure within via_s seconds (or the goal circle is reached)."""
    tgt = _wrap(np.atleast_1d(np.asarray(target_rel_deg, dtype=np.float64)))
    R = len(tgt)
    VIA_STATS["calls"] += 1
    VIA_STATS["rollouts"] += R
    if geo is None:
        geo = ([], None)
    areas, sec = geo[0], geo[1]
    cap = intr.get("far_cap", intr.get("cap"))
    pos_i = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
    vel_i = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
    keep = np.hypot(pos_i[:, 0], pos_i[:, 1]) >= intr["sep_km"]
    pos_i, vel_i = pos_i[keep], vel_i[keep]
    k_ = np.arange(1, n_side + 1)
    offs = np.concatenate([[0.0], np.stack([k_, -k_], axis=1).ravel() * float(step_deg)])   # 0, +s, -s, +2s, ..
    K = len(offs)
    v0, rate0 = float(speed_ms), float(turn_rate_dps)
    pos, hdg, des = np.zeros((R, 2)), np.zeros(R), tgt.copy()
    alive, done = np.ones(R, dtype=bool), np.zeros(R, dtype=bool)
    p10 = max(int(round(VIA_STEP_S / ARC_DT_S)) - 1, 0)
    for s_ in range(int(np.ceil(float(via_s) / VIA_STEP_S))):
        idx = np.flatnonzero(alive & ~done)
        if len(idx) == 0:
            break
        A = len(idx)
        if dv_ms != 0.0:                                   # mask_via_speed: speed action in the first decisions
            speed_ms = float(np.clip(v0 + dv_ms * min(s_ + 1, VIA_SPEED_STEPS), VIA_V_MIN, VIA_V_MAX))
            turn_rate_dps = rate0 * v0 / speed_ms          # same bank angle
        L = max(float(dist_km), speed_ms * intr["horizon_s"] / 1000.0)
        rel = _wrap(des[idx, None] + offs[None, :] - hdg[idx, None])          # [A, K] targets from the current heading
        pts, sl = arc_paths(rel.ravel(), speed_ms, turn_rate_dps, L)             # [A K, P, 2]
        a_ = np.deg2rad(np.repeat(hdg[idx], K))
        ca, sa = np.cos(a_)[:, None], np.sin(a_)[:, None]
        q = np.stack([pts[..., 0] * ca - pts[..., 1] * sa, pts[..., 0] * sa + pts[..., 1] * ca], axis=-1)
        q += np.repeat(pos[idx], K, axis=0)[:, None, :]
        P = q.shape[1]
        capd = np.zeros((A * K, P), dtype=bool)
        if cap is not None:
            capd = np.maximum.accumulate(np.hypot(q[..., 0] - cap[0], q[..., 1] - cap[1]) < cap[2], axis=1)
        ps = int(np.searchsorted(sl, float(dist_km), side="right"))               # path points of the static test
        flat = q[:, :ps].reshape(-1, 2)
        bad = np.zeros(len(flat), dtype=bool)
        for v in areas:
            bad |= points_in_polygon(flat, v)
        if SEG_ON[0] and len(areas) and ps > 0:        # mask_seg (same test as free_path)
            st_ = np.repeat(pos[idx], K, axis=0)[:, None, :]
            bad |= seg_cross(np.concatenate([st_, q[:, :ps - 1]], axis=1).reshape(-1, 2), flat, areas)
        if sec is not None:
            bad |= ~points_in_polygon(flat, sec)
        ok = ~(bad.reshape(A * K, ps) & ~capd[:, :ps]).any(axis=1)
        if len(pos_i):
            t = s_ * VIA_STEP_S + ARC_DT_S * np.arange(1, P + 1)
            sel = ARC_DT_S * np.arange(1, P + 1) <= intr["horizon_s"]
            other = pos_i[None, :, :] + vel_i[None, :, :] * t[sel][:, None, None] / 1000.0   # [P', M, 2]
            # Speed (2026-11-26): squared distance, min, then one sqrt. Same values as np.linalg.norm (numpy 2.2:
            # sqrt(x*x + y*y)), and sqrt is monotonic, so min(sqrt(d2)) == sqrt(min(d2)) exactly.
            df = q[:, sel][:, :, None, :] - other[None]                                         # [A K, P', M, 2]
            dd = df[..., 0] * df[..., 0] + df[..., 1] * df[..., 1]
            dd = np.where(capd[:, sel][:, :, None], np.inf, dd)
            ok &= np.sqrt(dd.min(axis=(1, 2))) >= intr["sep_km"]
        ok = ok.reshape(A, K)
        j = ok.argmax(axis=1)                              # the first free heading in the order 0, +s, -s, ..
        none = ~ok.any(axis=1)
        alive[idx[none]] = False
        g = np.flatnonzero(~none)
        if len(g) == 0:
            continue
        row = g * K + j[g]
        ii = idx[g]
        des[ii] = _wrap(des[ii] + offs[j[g]])
        relj = rel[g, j[g]]
        pos[ii] = q[row, min(p10, P - 1)]
        hdg[ii] = _wrap(hdg[ii] + np.sign(relj) * np.minimum(turn_rate_dps * VIA_STEP_S, np.abs(relj)))
        done[ii] = capd[row, :min(p10, P - 1) + 1].any(axis=1)
    return alive


VIA_LAST = dict(state=0, spd=0)      # last choose_offset_arc call: 2 = the output passes the rollout, 1 = plan continued, 0 = other
PLAN_STATS = dict(tried=0, viable=0, cont=0)


def plan_offset(geo, goal_rel_deg, prev_off, speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg, cont, n_side=9):
    """mask_via_plan (2026-11-25): the next step of the rollout model in the real shield. Candidates: prev_off (the
    last target heading, as an offset from the reference bearing) + (0, +s, -s, +2s, ..), not limited to the offset
    range. Returns (offset, state): the first free heading that passes the rollout (state 2); else, if cont, the
    first free heading (state 1: this is the plan that the rollout of the last decision followed); else None."""
    PLAN_STATS["tried"] += 1
    k_ = np.arange(1, n_side + 1)
    offs = np.concatenate([[0.0], np.stack([k_, -k_], axis=1).ravel() * float(step_deg)])
    cand = _wrap(float(prev_off) + offs)
    ok = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, dist_km) >= dist_km
    if ok.any():
        ok &= min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, intr) >= intr["sep_km"]
    if not ok.any():
        return None
    g = np.flatnonzero(ok)
    v = viable(geo, goal_rel_deg + cand[g], speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg)
    if v.any():
        PLAN_STATS["viable"] += 1
        return float(cand[g[int(v.argmax())]]), 2
    if cont:
        PLAN_STATS["cont"] += 1
        return float(cand[g[0]]), 1
    return None


def near_max_offset(geo, goal_rel_deg, req_off, speed_ms, turn_rate_dps, intr, dist_km, step_deg):
    """Rule P2 (mask_near_max): if an aircraft is inside sep_km (not in LoS) and closes, the statically free heading
    (full circle) and speed action with the largest predicted least distance to these aircraft over the horizon.
    Headings that keep sep_km to the other aircraft first. Returns (offset, speed action) or None (rule not active)."""
    pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
    if len(pos) == 0:
        return None
    d0 = np.hypot(pos[:, 0], pos[:, 1])
    rv = vel - np.array([speed_ms, 0.0])                 # relative velocity (own frame: the nose is +x)
    closing = (pos * rv).sum(axis=1) < 0.0
    near = (d0 < intr["sep_km"]) & (d0 >= 5.0 * 1.852) & closing
    if not near.any():
        return None
    NEAR_MAX_STATS["dec"] += 1
    if geo is None:
        geo = ([], None)
    cand = np.arange(-180.0, 180.0, float(step_deg))
    ok_s = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, dist_km) >= dist_km
    if not ok_s.any():
        return None
    far = dict(intr, pos=pos[~near], vel=vel[~near], near_km=0.0, tracks=None)
    best = None
    for spd, dv in ((0, 0.0), (-1, -VIA_SPEED_DV_MS), (1, VIA_SPEED_DV_MS)):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v
        pts, _ = arc_paths(goal_rel_deg + cand, v, rate, v * intr["horizon_s"] / 1000.0)
        t = ARC_DT_S * np.arange(1, pts.shape[1] + 1)
        other = pos[near][None] + vel[near][None] * t[:, None, None] / 1000.0          # [P, M, 2]
        dn = np.linalg.norm(pts[:, :, None, :] - other[None], axis=-1).min(axis=(1, 2))     # [C] least distance
        sep_o = min_separation(goal_rel_deg + cand, v, rate, far) if (~near).any() else np.full(len(cand), np.inf)
        for k in np.flatnonzero(ok_s):
            key = (0 if sep_o[k] >= intr["sep_km"] else 1, -round(float(dn[k]), 3), abs(spd),
                   abs(float(_wrap(cand[k] - req_off))))
            if best is None or key < best[0]:
                best = (key, float(cand[k]), spd)
    return best[1], best[2]


def relos_offset(geo, goal_rel_deg, req_off, speed_ms, turn_rate_dps, intr, dist_km, step_deg):
    """Rule I2 (mask_relos_nm): intr["relos"] [M] bool marks the aircraft that were in loss of separation (LoS) and
    are not yet beyond intr["relos_km"]. Candidates: full circle x speed action. Order: statically free; separation
    to the other aircraft; the fewest new LoS entries with the marked aircraft over the horizon; the earliest time
    after which the distance stays above relos_km; no speed change; nearest to the request.
    Returns (offset, speed action) or None (no marked aircraft)."""
    hot = np.asarray(intr["relos"], dtype=bool).reshape(-1)
    pos = np.asarray(intr["pos"], dtype=np.float64).reshape(-1, 2)
    vel = np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2)
    if len(pos) == 0 or len(hot) != len(pos) or not hot.any():
        return None
    RELOS_STATS["dec"] += 1
    if geo is None:
        geo = ([], None)
    cand = np.arange(-180.0, 180.0, float(step_deg))
    ok_s = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, dist_km) >= dist_km
    X = float(intr["relos_km"])
    in0 = bool((np.hypot(pos[hot, 0], pos[hot, 1]) < TRAP_LOS_KM).any())
    far = dict(intr, pos=pos[~hot], vel=vel[~hot], tracks=None)
    best = None
    for spd, dv in ((0, 0.0), (-1, -VIA_SPEED_DV_MS), (1, VIA_SPEED_DV_MS)):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v
        pts, _ = arc_paths(goal_rel_deg + cand, v, rate, v * intr["horizon_s"] / 1000.0)
        P = pts.shape[1]
        t = ARC_DT_S * np.arange(1, P + 1)
        other = pos[hot][None] + vel[hot][None] * t[:, None, None] / 1000.0             # [P, M, 2]
        dd = np.linalg.norm(pts[:, :, None, :] - other[None], axis=-1).min(axis=2)       # [C, P] nearest marked aircraft
        ins = np.concatenate([np.full((len(cand), 1), in0), dd < TRAP_LOS_KM], axis=1)
        entries = (ins[:, 1:] & ~ins[:, :-1]).sum(axis=1)                               # new LoS entries on the path
        below = dd < X
        last = np.where(below.any(axis=1), P - 1 - below[:, ::-1].argmax(axis=1), -1)
        t_clear = np.where(last >= 0, t[np.maximum(last, 0)], 0.0)
        sep_o = min_separation(goal_rel_deg + cand, v, rate, far) if (~hot).any() else np.full(len(cand), np.inf)
        for k in range(len(cand)):
            key = (0 if ok_s[k] else 1, 0 if sep_o[k] >= intr["sep_km"] else 1, int(entries[k]), float(t_clear[k]),
                   abs(spd), abs(float(_wrap(cand[k] - req_off))))
            if best is None or key < best[0]:
                best = (key, float(cand[k]), spd)
    return best[1], best[2]


def exit_offset(zones, sector, goal_rel_deg, req_off, speed_ms, turn_rate_dps, intr, step_deg, length_km=80.0):
    """Rule P7 (mask_exit): the own aircraft (origin) is inside an area. Per heading of the full circle: the path
    length to the first point outside all areas. Order: enters no other area before that point and stays in the
    sector, keeps the separation, shortest way out, nearest to the request. Returns the offset or None (not inside,
    or no heading leaves the areas within length_km)."""
    polys = [np.asarray(z, dtype=np.float64).reshape(-1, 2) for z in zones]
    polys = [v for v in polys if len(v) >= 3]
    o = np.zeros((1, 2))
    home = [i for i, v in enumerate(polys) if points_in_polygon(o, v)[0]]
    if not home:
        return None
    EXIT_STATS["dec"] += 1
    cand = np.arange(-180.0, 180.0, float(step_deg))
    pts, sl = arc_paths(goal_rel_deg + cand, speed_ms, turn_rate_dps, length_km)
    C, P = pts.shape[:2]
    flat = pts.reshape(-1, 2)
    ins_home, ins_other = np.zeros(C * P, dtype=bool), np.zeros(C * P, dtype=bool)
    for i, v in enumerate(polys):
        if i in home:
            ins_home |= points_in_polygon(flat, v)
        else:
            ins_other |= points_in_polygon(flat, v)
    ins_home, ins_other = ins_home.reshape(C, P), ins_other.reshape(C, P)
    out_sec = np.zeros((C, P), dtype=bool)
    if sector is not None:
        sv = np.asarray(sector, dtype=np.float64).reshape(-1, 2)
        if len(sv) >= 3:
            out_sec = ~points_in_polygon(flat, sv).reshape(C, P)
    free = ~ins_home & ~ins_other
    has = free.any(axis=1)
    if not has.any():
        return None
    first = np.where(has, free.argmax(axis=1), P - 1)
    before = np.arange(P)[None, :] <= first[:, None]
    bad = ((ins_other | out_sec) & before).any(axis=1) | ~has
    sep_bad = np.zeros(C, dtype=bool)
    if intr is not None:
        sep_bad = min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, intr) < intr["sep_km"]
    key = [(int(bad[k]), int(sep_bad[k]), float(sl[first[k]]), abs(float(_wrap(cand[k] - req_off)))) for k in range(C)]
    k = min(range(C), key=lambda j: key[j])
    return float(cand[k])


def choose_offset_arc(geo, goal_rel_deg, req_off, cur_off, goal_offset_deg, dist_km, step_deg, speed_ms,
                      turn_rate_dps, goal_km=np.inf, intr=None, starboard_deg=0.0, pref_km=0.0, pref_req=0,
                      deadend_km=0.0, look_s=0.0, look_deg=90.0, goal_km_ref=np.inf, look_km=0.0):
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
    look = look_s > 0.0 and intr is not None
    far_s = float(intr.get("far_s", 0.0)) if intr is not None else 0.0
    far = far_s > 0.0                                  # soft long horizon (mask_far_s, 2026-11-25)
    via_s = float(intr.get("via_s", 0.0)) if intr is not None else 0.0
    via = via_s > 0.0                                  # survival rollout (mask_via_s, 2026-11-25)
    soft_any = False                                   # a heading passes the second rollout (mask_via_soft_nm)
    VIA_LAST["state"], VIA_LAST["spd"] = 0, 0
    if intr is not None and intr.get("relos") is not None:   # rule I2: an aircraft was in loss of separation
        rl = relos_offset(geo, goal_rel_deg, req_off, speed_ms, turn_rate_dps, intr, dist_km, step_deg)
        if rl is not None:
            VIA_LAST["spd"] = rl[1]
            return rl[0], True, False
    if intr is not None and intr.get("near_max", 0):   # rule P2: an aircraft inside the mask distance closes
        nm = near_max_offset(geo, goal_rel_deg, req_off, speed_ms, turn_rate_dps, intr, dist_km, step_deg)
        if nm is not None:
            VIA_LAST["spd"] = nm[1]
            return nm[0], True, False
    plan = int(intr.get("via_plan", 0)) if via else 0
    prev_off = float(intr.get("via_prev_off", np.nan)) if plan else np.nan
    if far:
        intr_far = dict(intr, horizon_s=far_s, cap=intr.get("far_cap", intr.get("cap")), tracks=None)
        FAR_STATS["dec"] += 1
    if look:
        LOOK_STATS["dec"] += 1
    req_rank = 0                                       # soft tests the request fails: 2 = long horizon, 1 = escape
    if req_ok and not soft:
        if look and not escape_ok(geo, goal_rel_deg, goal_rel_deg + req_off, speed_ms, turn_rate_dps, intr, look_s,
                                  dist_km, goal_km_ref, step_deg, look_deg, look_km)[0]:
            req_rank += 1
            LOOK_STATS["req_unsafe"] += 1
        if far and min_separation(goal_rel_deg + req_off, speed_ms, turn_rate_dps, intr_far)[0] < intr["sep_km"]:
            req_rank += 2
            FAR_STATS["req_unsafe"] += 1
        if via and not viable(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg)[0]:
            req_rank += 4
            VIA_STATS["req_bad"] += 1
        if req_rank == 0:
            VIA_LAST["state"] = 2 if via else 0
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
    free_req = bool(req_ok and not soft)               # the hard tests allow the request (a soft test failed)
    soft_pick = False
    if (look or far or via) and (ok.any() or free_req):   # soft tiers: the lowest rank wins
        rank = np.zeros(len(cand), dtype=int)          # weights: 8 = rollout fails, 4 = far conflict,
        req_rank = (req_rank & 1) + 4 * ((req_rank >> 1) & 1) + 8 * (req_rank >> 2)   # 2 = short free path, 1 = no escape
        if ok.any():
            if look:
                esc = np.zeros(len(cand), dtype=bool)
                esc[ok] = escape_ok(geo, goal_rel_deg, goal_rel_deg + cand[ok], speed_ms, turn_rate_dps, intr,
                                    look_s, dist_km, goal_km_ref, step_deg, look_deg, look_km)
                rank += (~esc).astype(int)
            if far:
                rank += 4 * (min_separation(goal_rel_deg + cand, speed_ms, turn_rate_dps, intr_far) < intr["sep_km"])
                fkm = float(intr.get("far_km", 0.0))
                if fkm > 0.0 and ((req_rank & 4) or not free_req):   # far conflict: also a long free path
                    fk = min(fkm, ARC_FALLBACK_FACTOR * dist_km, float(intr.get("goal_real_km", np.inf)))
                    rank += 2 * (d < fk)
            if via:
                nv = np.ones(len(cand), dtype=bool)
                nv[ok] = ~viable(geo, goal_rel_deg + cand[ok], speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg)
                rank += 8 * nv
                if nv[ok].all():
                    VIA_STATS["none"] += 1
                    soft_km = float(intr.get("via_soft_km", 0.0))
                    if soft_km > 0.0 and (req_rank >= 8 or not free_req):   # second rollout, smaller separation
                        i_soft = dict(intr, sep_km=soft_km)
                        nv2 = np.ones(len(cand), dtype=bool)
                        nv2[ok] = ~viable(geo, goal_rel_deg + cand[ok], speed_ms, turn_rate_dps, i_soft, via_s, dist_km,
                                          step_deg)
                        rank += 8 * nv2
                        if free_req and not viable(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps, i_soft, via_s,
                                                   dist_km, step_deg)[0]:
                            req_rank += 8
                        soft_any = bool((~nv2[ok]).any())
                        VIA_STATS["soft"] += int(soft_any)
                    if int(intr.get("via_speed", 0)) and (req_rank >= 8 or not free_req) and not soft_any:
                        for sc_, dv_ in ((-1, -VIA_SPEED_DV_MS), (1, VIA_SPEED_DV_MS)):   # rule P1: speed rollout
                            if (sc_ < 0 and speed_ms <= VIA_V_MIN + 1.0) or (sc_ > 0 and speed_ms >= VIA_V_MAX - 1.5):
                                continue
                            vs_ = viable(geo, goal_rel_deg + cand[ok], speed_ms, turn_rate_dps, intr, via_s, dist_km,
                                         step_deg, dv_ms=dv_)
                            if vs_.any():
                                nv3 = np.ones(len(cand), dtype=bool)
                                nv3[ok] = ~vs_
                                rank += 8 * nv3
                                if free_req and not viable(geo, goal_rel_deg + req_off, speed_ms, turn_rate_dps, intr,
                                                           via_s, dist_km, step_deg, dv_ms=dv_)[0]:
                                    req_rank += 8
                                soft_any = True
                                VIA_LAST["spd"] = sc_
                                VIA_STATS["speed"] += 1
                                break
        best = int(rank[ok].min()) if ok.any() else 99
        if plan and best >= 8 and (req_rank >= 8 or not free_req) and np.isfinite(prev_off):
            po = plan_offset(geo, goal_rel_deg, prev_off, speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg,
                             bool(intr.get("via_prev_left", 0.0) > 0.0) and not soft_any)
            if po is not None:                         # no heading in the offset range passes the rollout
                VIA_LAST["state"], VIA_LAST["spd"] = po[1], 0
                return po[0], True, False
        if via and best < 8 and int(intr.get("via_side", 0)) and np.isfinite(cur_off):   # rule P3: keep the side
            sd = float(_wrap(cur_off - req_off))           # side of the current heading from the request
            if abs(sd) > 0.5 * float(step_deg):
                same = ok & (rank < 8) & ((cand - req_off) * np.sign(sd) >= -1e-9)
                if same.any() and not same[ok & (rank == best)].all():
                    SIDE_STATS["dec"] += 1
                if same.any():
                    ok = same
                    best = int(rank[ok].min())
        if free_req:                                   # change a free request only for a heading of a better tier
            if best >= req_rank:
                LOOK_STATS["none_safe"] += 1
                VIA_LAST["state"] = 2 if (via and req_rank < 8) else 0
                return float(req_off), False, False
            LOOK_STATS["changed"] += 1
            soft_pick = True
        elif best > 0:
            LOOK_STATS["none_safe"] += 1
        ok = ok & (rank == best)
        VIA_LAST["state"] = 2 if (via and best < 8) else 0
    if not ok.any():
        VIA_LAST["state"], VIA_LAST["spd"] = 0, 0
        if plan and not soft and np.isfinite(prev_off):   # trap in the offset range: the plan first
            po = plan_offset(geo, goal_rel_deg, prev_off, speed_ms, turn_rate_dps, intr, via_s, dist_km, step_deg,
                             bool(intr.get("via_prev_left", 0.0) > 0.0))
            if po is not None:
                VIA_LAST["state"] = po[1]
                return po[0], True, False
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
    anchor = req_off
    if far and intr.get("far_side", 0) and np.isfinite(cur_off) and abs(cur_off) <= G + 1e-9:
        anchor = float(cur_off)                        # mask_far_side: nearest to the current heading (no side change)
    if plan >= 2 and np.isfinite(prev_off) and intr.get("via_prev_proj", False):
        anchor = float(np.clip(prev_off, -G, G)) if abs(prev_off) <= 180.0 else req_off   # plan: nearest to the last target
    gap = np.abs(cand - anchor) + float(starboard_deg) * (cand < anchor - 1e-9)   # right-hand rule (fixed: arc mode)
    best = gap[ok].min()
    tied = np.flatnonzero(ok & (np.abs(gap - best) <= 1e-9))
    k = tied[int(np.abs(cand[tied] - cur_off).argmin())]
    if far and soft_pick:
        FAR_STATS["changed"] += 1
    return float(cand[k]), True, False


def offset_check(geo, goal_rel_deg, offs, dist_km, speed_ms, turn_rate_dps, goal_km=np.inf, intr=None):
    """For offsets offs (degrees from the reference bearing): (statically free [N] bool, predicted separation [N] km;
    inf without traffic). Same tests as choose_offset_arc (mask_hold)."""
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
                 pref_km=0.0, full=False, sec_km=0.0):
    """mask_tight: the candidate nearest to the request that keeps a free turning circle and the traffic separation
    (preferred separation first). full: candidates over the full circle. sec_km > 0 (mask_tight 3): the path must
    also stay in the sector over this distance (or reach the goal capture circle). Returns the offset or None."""
    if intr is None:
        return None
    G = float(goal_offset_deg)
    cand = np.arange(-180.0, 180.0, float(step_deg)) if full else np.linspace(-G, G, int(round(2.0 * G / float(step_deg))) + 1)
    ok = loiter_ok(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps)
    if sec_km > 0.0 and geo is not None and geo[1] is not None:
        ok &= free_path(([], geo[1]) + tuple(geo[2:]), goal_rel_deg + cand, speed_ms, turn_rate_dps, sec_km) >= sec_km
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


FB2_NEAR_T0_S = 30.0                                   # near aircraft: separation counted from this time on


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
    FB2_LAST["level"] = 0
    if not ok_s.any():
        FB2_LAST["level"] = 3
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
        farbad = np.zeros(len(cand), dtype=int)
        if intr.get("far_fb", 0) and float(intr.get("far_s", 0.0)) > 0.0:   # mask_far_fb (2026-11-25)
            farbad = (min_separation(goal_rel_deg + cand, v, rate, dict(intr, horizon_s=float(intr["far_s"]),
                                     cap=intr.get("far_cap", intr.get("cap")), tracks=None)) < intr["sep_km"]).astype(int)
        if intr.get("far_fb", 0) and float(intr.get("via_s", 0.0)) > 0.0:   # survival rollout in the trap fallback
            g_ = np.flatnonzero(ok_s & (sep >= intr["sep_km"]))
            if len(g_):
                nv_ = ~viable(geo, goal_rel_deg + cand[g_], v, rate, intr, float(intr["via_s"]), dkm, step_deg)
                farbad[g_] += 2 * nv_.astype(int)
                if nv_.all() and float(intr.get("via_soft_km", 0.0)) > 0.0:   # mask_via_soft_nm: second rollout
                    farbad[g_] += 2 * (~viable(geo, goal_rel_deg + cand[g_], v, rate,
                                               dict(intr, sep_km=float(intr["via_soft_km"])), float(intr["via_s"]),
                                               dkm, step_deg)).astype(int)
        for k in np.flatnonzero(ok_s):
            key = (0 if sep[k] >= intr["sep_km"] else 1, int(farbad[k]) if sep[k] >= intr["sep_km"] else 0,
                   abs(_wrap(cand[k] - req_off)) if sep[k] >= intr["sep_km"]
                   else -sep[k], abs(spd), abs(_wrap(cand[k] - cur_off)))
            if best_key is None or key < best_key:
                best_key, best_sep = key, (float(cand[k]), spd)
    FB2_LAST["level"] = int(best_key[0])
    return best_sep


def choose_trap_los(geo, goal_rel_deg, req_off, cur_off, dist_km, step_deg, speed_ms, turn_rate_dps, goal_km,
                    intr, dv_ms, los_km=TRAP_LOS_KM, no_exit=False):
    """Rule I1 (mask_trap_rules 2; SA port of choose_trap_fb3 of the MA code, los_first). Call it when
    choose_trap_fb2 found no statically free and separated heading. Candidates: full circle x speed. Levels:
    0.5 statically free, separation >= los_km: the largest separation;
    1   NOT statically free (area entry or sector exit), separation >= sep_km: the longest free path before the
        area or the edge, then nearest to req_off.
    no_exit (mask_trap_rules 6): level 1 takes only headings whose path stays in the sector (area entry only).
    Returns (offset, speed action, level) or None (no candidate of these levels: keep the fb2 output)."""
    if geo is None:
        geo = ([], None)
    dkm = min(float(dist_km), float(goal_km))
    cand = np.arange(-180.0, 180.0, float(step_deg))
    d = free_path(geo, goal_rel_deg + cand, speed_ms, turn_rate_dps, ARC_FALLBACK_FACTOR * dkm)
    ok_s = d >= dkm
    in_sec = np.ones(len(cand), dtype=bool)
    if no_exit and geo[1] is not None:
        in_sec = free_path(([], geo[1]), goal_rel_deg + cand, speed_ms, turn_rate_dps,
                           ARC_FALLBACK_FACTOR * dkm) >= dkm
    best_key, best = None, None
    for rank, (spd, dv) in enumerate(((0, 0.0), (-1, -float(dv_ms)), (1, float(dv_ms)))):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v
        sep = separation_all(goal_rel_deg + cand, v, rate, intr)
        for k in range(len(cand)):
            if ok_s[k] and sep[k] >= los_km:
                key = (0.5, -sep[k], rank, abs(_wrap(cand[k] - cur_off)))
            elif (not ok_s[k]) and in_sec[k] and sep[k] >= intr["sep_km"]:
                key = (1.0, -d[k], rank, abs(_wrap(cand[k] - req_off)))
            else:
                continue
            if best_key is None or key < best_key:
                best_key, best = key, (float(cand[k]), spd)
    if best is None:
        return None
    return best[0], best[1], best_key[0]


def speed_option(geo, goal_rel_deg, req_off, speed_ms, turn_rate_dps, dist_km, goal_km, intr, dv_ms):
    """mask_speed (2026-11-23): the request is blocked; test the own speed -dv and +dv on the requested heading.
    Returns the speed action (-1 / +1) whose path is statically free and keeps separation >= sep_km (the larger
    separation first), or 0 if neither does."""
    if intr is None:
        return 0
    if geo is None:
        geo = ([], None)
    dkm = min(float(dist_km), float(goal_km))
    tgt = np.array([goal_rel_deg + req_off])
    best, best_sep = 0, -np.inf
    for spd, dv in ((-1, -float(dv_ms)), (1, float(dv_ms))):
        v = max(speed_ms + dv, 50.0)
        rate = turn_rate_dps * speed_ms / v
        if free_path(geo, tgt, v, rate, dkm)[0] < dkm:
            continue
        sep = float(min_separation(tgt, v, rate, intr)[0])
        if sep >= intr["sep_km"] and sep > best_sep:
            best, best_sep = spd, sep
    return best
