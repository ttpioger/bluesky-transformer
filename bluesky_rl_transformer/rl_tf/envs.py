"""Environment side of the final multi-agent method: FlightEnv wraps the competition environment.

FlightEnv adds, around the unchanged BlueSky environment and its metrics:
- the exact geometry for the lidar and the shield (areas, sector, other aircraft, goal; own frame, km);
- the action mapping (the policy requests a heading relative to a reference bearing);
- the route around the restricted areas and its rules (rl_tf/route.py);
- the shield, which tests and corrects the requested heading (rl_tf/heading_mask.py);
- the reward of the training (only for the value ep_return in the result rows) and the counts per flight.
ObsBuilder makes the model input (frame stack and tokens). rollout_episode flies one episode.
"""
from __future__ import annotations
import os
from collections import deque
from types import SimpleNamespace
import numpy as np
from .lidar import (own_state, state_dim, extra_dim, N_CHANNELS, ACT_FEATURES, GEOM_KEY, NM2KM, DEG2KM,
                    to_own_frame, zone_distance, points_in_polygon)
from .heading_mask import MASK_DEFAULTS, mask_geometry, choose_offset, mask_polys, choose_offset_arc, choose_trap_fb2, \
    choose_trap_fb3, offset_check, choose_tight
from . import heading_mask as _hm
from .route import route_plan
from . import route as _route
ROUTE_WINDOW = 60            # decisions (10 s each) of the route progress guard (30 switched off 25 % of the flights)
ROUTE_MIN_PROGRESS_NM = 3.0  # least fall of the goal distance over that window, else the route goes off
ROUTE_LEVELS = 4             # route options of the planner: option 1 = margin, 2 = margin / 2, 3 = margin / 4

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window for rgb_array rendering

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]
ROW_SKIP = ("total_reward", "mask_angle_sum_deg")   # info numbers that metrics_row does not copy


def hdg_command_fix(hdg, turn, d_heading):
    """Turn action that gives a heading command BlueSky accepts. Returns (turn, changed).
    core/actions.py writes the new heading, (hdg + turn * d_heading + 180) % 360 - 180, into the command text with
    no number format. Python writes a value below 1e-4 as "3.5e-05". BlueSky rejects this text (traceback
    "txt2hdg needs either a float") and the aircraft keeps its old heading for one decision. For such a value the
    turn moves toward 0 in steps of 0.0002 degrees. hdg: the value of bs.traf.hdg (same arithmetic as the command)."""
    t, k = float(turn), 0
    while "e" in f"{(hdg + t * d_heading + 180) % 360 - 180}" and k < 8:
        k += 1
        t = float(turn) - float(np.copysign(k * 2e-4 / d_heading, turn))
    return t, k > 0


# Reward. Unit of the time terms: per simulated second. Event terms: once per entry or exit.
# Hard constraint (user, 2026-11-11): the reward has only negative terms. No waypoint reward. check_reward
# rejects a positive weight.
# 2026-11-11 (user): the no-fly zone terms were -50 per second and -500 per entry. With these values the
# policy of sa_tf_neg_s0 flew a circle at its start point. The zone terms are now -10 and -100, and the
# goal-distance term gives a cost to each second far from the goal.
REWARD_DEFAULTS = dict(drift_penalty=-0.01, time_penalty=-5.0, intrusion_penalty=-10.0,
                       restricted_penalty=-10.0, sector_exit_penalty=-50.0,
                       zone_entry_penalty=-100.0, sector_exit_event_penalty=-500.0, turn_change_penalty=0.0,
                       goal_distance_penalty=-0.05, heading_penalty=0.0,
                       intrusion_event_penalty=0.0)

def check_reward(rw):
    """Hard constraint: every reward weight is zero or negative, so the reward of each step is <= 0."""
    bad = {k: v for k, v in rw.items() if v > 0.0}
    if bad:
        raise ValueError(f"the reward has only negative terms; positive weights are not allowed: {bad}")
    return rw


# v2 options: the action mapping, the margin terms of the reward and the shield. A model file gives the first two;
# the shield values are those of rl_tf/heading_mask.py (MASK_DEFAULTS = the final set).
# action_map "goal": the turn action a in [-1, 1] commands the heading (bearing to the goal + a * goal_offset_deg).
#   The wrapper sends the heading change to that target, clipped to +-d_heading of the environment (default 45 deg,
#   constructor unchanged; the aircraft turns less than 45 deg in a 10 s decision). "rel": the action of the env.
# cpa_margin_penalty: per second, times max over the other aircraft of (1 - d_cpa / margin) (0 when d_cpa >= margin);
#   d_cpa = closest distance on straight lines within cpa_horizon_s. Margin = cpa_margin_nm (5 NM = separation).
# zone_margin_penalty: per second, times (1 - d_zone / zone_buffer_km) (0 when d_zone >= buffer; 1 inside a zone).
# Both margin weights are <= 0 (the reward has only negative terms).
# timeout_penalty (2026-11-20): <= 0, added once when a flight ends at the time limit with the goal not reached
#   (a clean flight needs the goal; before, the time limit had no cost of its own). 0 = off.
# heading_mask and mask_* (action_map "goal" only): see rl_tf/heading_mask.py.
V2_DEFAULTS = dict(action_map="goal", goal_offset_deg=90.0, cpa_margin_penalty=0.0, cpa_margin_nm=7.5,
                   cpa_horizon_s=120.0, zone_margin_penalty=0.0, zone_buffer_km=10.0, timeout_penalty=0.0,
                   **MASK_DEFAULTS)


NO_SHIELD = dict(action_map="rel", heading_mask=0, mask_route=0, mask_area_goal=0)   # the bare environment actions


def v2_kwargs(c):
    """v2 options from a dict of run arguments (old checkpoints: the defaults)."""
    c = c if isinstance(c, dict) else vars(c)
    out = {k: (c.get(k) if c.get(k) is not None else v) for k, v in V2_DEFAULTS.items()}
    if out["action_map"] not in ("rel", "goal"):
        raise ValueError(f"action_map must be rel or goal, got {out['action_map']}")
    if out["cpa_margin_penalty"] > 0.0 or out["zone_margin_penalty"] > 0.0:
        raise ValueError("the margin penalties must be <= 0 (the reward has only negative terms)")
    if out["timeout_penalty"] > 0.0:
        raise ValueError("timeout_penalty must be <= 0 (the reward has only negative terms)")
    if out["heading_mask"] and out["action_map"] != "goal":
        raise ValueError("heading_mask needs action_map goal")
    if out["mask_route"] and out["action_map"] != "goal":
        raise ValueError("mask_route needs action_map goal")
    if out["heading_mask"] and (out["mask_dist_km"] < 0.0 or out["mask_margin_km"] < 0.0):
        raise ValueError("mask_dist_km and mask_margin_km must be >= 0")
    if out["mask_mode"] not in ("ray", "arc"):
        raise ValueError(f"mask_mode must be ray or arc, got {out['mask_mode']}")
    if out["heading_mask"] and out["mask_intruders"] and out["mask_mode"] != "arc":
        raise ValueError("mask_intruders needs mask_mode arc")
    return out


def cpa_margin_cost(g, margin_km, horizon_s):
    """max over the other aircraft of (1 - d_cpa / margin_km), clipped to [0, 1]; d_cpa = closest distance (km)
    in [0, horizon_s] if both fly straight. g: geometry of one observation (own frame, km; aircraft_vel in m/s)."""
    p = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return 0.0
    v = np.asarray(g["aircraft_vel"], dtype=np.float64).reshape(-1, 2) / 1000.0      # km/s
    vv = (v * v).sum(-1)
    t = np.where(vv > 1e-12, -(p * v).sum(-1) / np.maximum(vv, 1e-12), 0.0)
    t = np.clip(t, 0.0, horizon_s)
    d = np.hypot(*(p + v * t[:, None]).T)
    return float(np.clip(1.0 - d / margin_km, 0.0, 1.0).max())


def zone_margin_cost(g, buffer_km):
    """(1 - d / buffer_km) clipped to [0, 1]; d = distance (km) from the own aircraft to the nearest zone."""
    d = zone_distance(g["zones"])
    return float(np.clip(1.0 - d / buffer_km, 0.0, 1.0)) if np.isfinite(d) else 0.0


class FlightEnv:
    """The multi-agent competition environment with the geometry, the action mapping, the route and the shield.

    reset(seed) -> {id: obs}. step({id: action}) -> obs, reward, terminated, truncated, info (dicts by id).
    `agents` is the list of live aircraft ids after the call. `ids` is the fixed list of all ids.
    """

    def __init__(self, n_agents=10, render_mode=None, v2=None, **reward):
        """v2: see V2_DEFAULTS; None = NO_SHIELD (the bare environment actions). reward: the reward weights."""
        reward.pop("reach_reward", None)                 # key of older checkpoints; the waypoint reward is removed
        rw = check_reward({**REWARD_DEFAULTS, **reward})
        self.rw = rw
        kw = dict(reach_reward=0.0, drift_penalty=rw["drift_penalty"],
                  intrusion_penalty=rw["intrusion_penalty"], restricted_area_penalty=rw["restricted_penalty"],
                  sector_exit_penalty=rw["sector_exit_penalty"])
        self.v2 = v2_kwargs(NO_SHIELD if v2 is None else v2)
        from bluesky_zoo.competition_v0 import CompetitionZooEnv
        self.env = CompetitionZooEnv(n_agents=n_agents, render_mode=render_mode, **kw)
        self.ids = list(self.env.possible_agents)
        self.agents = []
        self._prev = {}
        self.last_exec = None                          # heading mask: executed policy actions of the last step
        self._mask_stats = {}
        self._route_stats = {}                         # route around the areas: decisions with a route point
        self.extra_info = False                        # evaluation (2026-11-21): start geometry in the infos
        self._start_info = {}

    def reset(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        self.agents = list(obs)
        self._prev = {a: dict(t=0.0, zone=0.0, exit=0.0, turn=0.0, intr=0.0) for a in self.agents}
        self._geom = {}
        self._goal_fix = {}                            # per flight: areas left out and approach point (mask_area_goal)
        self._gaps = None                              # narrow passages of this scenario (mask_route_oneway_km)
        self._claims, self._yield = {}, {}             # one-way rule (mask_route_oneway_km)
        self._add_geometry(obs)
        self.last_exec = None
        if self.extra_info:                            # start geometry: distance to the nearest real area (0 = inside)
            self._start_info = {}                      # and to the nearest other aircraft (not scored)
            for a in obs:
                d = zone_distance(self._geom[a]["zones"])
                ac = np.asarray(self._geom[a]["aircraft"], dtype=np.float64).reshape(-1, 2)
                sep = float(np.hypot(ac[:, 0], ac[:, 1]).min()) / NM2KM if len(ac) else 999.0
                self._start_info[a] = {"start_area_km": float(min(d, 999.0)), "start_min_sep_nm": float(min(sep, 999.0))}
        if self.v2["heading_mask"]:                    # per flight: decisions, projected, sum of |angle|, fallbacks
            self._mask_stats = {a: dict(dec=0, proj=0, angle=0.0, fb=0) for a in self.ids}
        self._route_stats = {a: dict(dec=0, via=0, off=0, hist=[]) for a in self.ids}
        self._cmd_stats = {a: dict(hdg_text_fixed=0, act_nonfinite=0) for a in self.ids}   # see env_action
        self._intent = {}                              # commanded headings of this flight (mask_intent)
        self._trap_last, self._trap_step = {}, 0       # mask_trap_rules: decision count of the last trap fallback
        self._orbit = {}                               # mask_orbit_break: run of limit requests per aircraft
        self._route_obs(obs)                           # after the route statistics of the new flight
        return obs

    def env_action(self, actions):
        """Policy actions by id -> actions of the competition environment (action_map). "rel": no change."""
        if self.v2["action_map"] == "rel":
            return actions
        import bluesky as bs
        from core.tools import kwikqdrdist
        inner, out = self.env.unwrapped, {}
        mask = bool(self.v2["heading_mask"])
        self._trap_step += 1
        if mask:
            self.last_exec = {}
            self._fb2_spd = {}
        for a in actions:
            act = np.asarray(actions[a], dtype=np.float64).copy()
            if not np.isfinite(act).all():             # BlueSky reads the text "nan" as an airport name: no change
                act[:] = 0.0
                self._cmd_stats[a]["act_nonfinite"] += 1
            idx = bs.traf.id2idx(a)
            if mask:
                ex = np.clip(act, -1.0, 1.0)
            if idx >= 0:
                goal = inner._goal[a]
                if self.v2.get("mask_area_goal", 0):   # approach point of a goal inside or near an area
                    goal = self._goal_fix.get(a, {}).get("eff") or goal
                qdr, dist_nm = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], goal[0], goal[1])
                if self.v2.get("mask_route", 0):        # route around the areas (2026-11-22, rl_tf/route.py)
                    qdr, dist_nm = self._route_ref(a, float(qdr), float(dist_nm), float(bs.traf.hdg[idx]))
                if mask:                               # heading mask (2026-11-21), rl_tf/heading_mask.py
                    ex[0] = self._mask_turn(a, float(qdr), float(dist_nm) * NM2KM, float(bs.traf.hdg[idx]), ex[0], idx)
                    target = float(qdr) + float(ex[0]) * self.v2["goal_offset_deg"]
                else:
                    target = float(qdr) + float(np.clip(act[0], -1.0, 1.0)) * self.v2["goal_offset_deg"]
                _d = (target - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0   # fix 2026-11-24: the heading
                _dh = float(inner.d_heading)                                   # BlueSky is given (turn clipped)
                self._intent[a] = (float(bs.traf.hdg[idx]) + float(np.clip(_d, -_dh, _dh))) % 360.0
                if int(self.v2.get("mask_intent", 0)) >= 2:   # the full commanded heading (the plan of this aircraft)
                    self._intent[a] = target % 360.0
                delta = (target - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0
                act[0] = float(np.clip(delta / float(inner.d_heading), -1.0, 1.0))
                if self.v2.get("mask_goal_slow", 0) and len(act) > 1:    # no circling around the goal (2026-11-25)
                    g_real = inner._goal[a]
                    q_g, d_g = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], g_real[0], g_real[1])
                    if float(d_g) * NM2KM < _hm.GOAL_SLOW_KM and \
                            abs((float(q_g) - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0) > _hm.GOAL_SLOW_DEG:
                        act[1] = -1.0
                if mask and self._fb2_spd.get(a, 0) and len(act) > 1:   # fb2 trap: speed action of this decision
                    act[1] = float(self._fb2_spd[a])
                if not np.isfinite(act).all():
                    act[:] = 0.0
                    self._cmd_stats[a]["act_nonfinite"] += 1
                act[0], fixed = hdg_command_fix(bs.traf.hdg[idx], act[0], inner.d_heading)
                self._cmd_stats[a]["hdg_text_fixed"] += int(fixed)
            out[a] = act
            if mask:
                self.last_exec[a] = np.clip(ex, -1.0, 1.0).astype(np.float32)   # fb2 offsets beyond +-G: clipped
        return {a: out[a] for a in actions}

    def _route_ref(self, a, qdr, dist_nm, hdg):
        """Reference bearing and distance (NM) for action_map goal: the route point ahead on the area-free route, or
        the goal. Progress guard: if the goal distance did not fall by ROUTE_MIN_PROGRESS_NM over the last
        ROUTE_WINDOW decisions, the route stays off for this aircraft for the rest of the flight (smoke run of
        2026-11-22: a few flights circled until the time limit)."""
        st = self._route_stats.setdefault(a, dict(dec=0, via=0, off=0, hist=[]))
        st["dec"] += 1
        h = st["hist"]
        plan = None
        reason = None                                  # reason of the route plan (goal rescue)
        prog = dist_nm                                 # progress measure: straight goal distance (NM), as before
        if not st["off"]:
            g = self._geom[a]
            gx, gy = g["goal"]
            (nx, ny), plen = self._plan_route(self._zones_outside(g["zones"]), g, float(self.v2["mask_route_km"]), a)
            why = st.setdefault("why", {})
            why[_route.LAST_REASON[0]] = why.get(_route.LAST_REASON[0], 0) + 1
            reason = _route.LAST_REASON[0]
            plan = (nx, ny, gx, gy)
            if self.v2.get("mask_route_progress", 0):  # 2026-11-23: remaining path length (NM); a detour
                prog = plen / NM2KM                    # around areas then counts as progress
        h.append(prog)
        guard = int(self.v2.get("mask_route_guard", 1))
        if guard and not st["off"] and len(h) > ROUTE_WINDOW and h[-1 - ROUTE_WINDOW] - prog < ROUTE_MIN_PROGRESS_NM:
            if guard == 2 and int(st.get("opt", 0)) < ROUTE_LEVELS - 1:   # next route option, new window (2026-11-25)
                st["opt"] = int(st.get("opt", 0)) + 1
                st["n_opt"] = st.get("n_opt", 0) + 1
                h.clear()
                h.append(prog)
            else:
                st["off"] = 1
                st["n_off"] = st.get("n_off", 0) + 1
        K = float(self.v2.get("mask_rescue", 0.0))
        if K > 0.0:                                    # goal rescue (2026-11-29): see rl_tf/heading_mask.py
            fx = self._goal_fix.get(a)
            if fx is not None and not fx.get("cross") and not fx.get("crossed") and \
                    (st["off"] or reason in ("no_path", "near_fail")):
                import bluesky as bs
                i_ = bs.traf.id2idx(a)
                gs_ = max(float(bs.traf.gs[i_]), 50.0) if i_ >= 0 else 150.0
                left_km = float(self._geom[a].get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit) * gs_ / 1000.0
                if left_km < K * dist_nm * NM2KM:      # the time left is short for the straight distance
                    fx["cross"] = fx["rescue"] = True
        if st["off"]:
            self._claims.pop(a, None)                  # no route: no passage claim (one-way rule)
            return qdr, dist_nm
        nx, ny, gx, gy = plan
        if abs(nx - gx) < 1e-9 and abs(ny - gy) < 1e-9:
            return qdr, dist_nm
        st["via"] += 1
        return (hdg + float(np.degrees(np.arctan2(ny, nx)))) % 360.0, float(np.hypot(nx, ny)) / NM2KM

    def _mask_turn(self, a, qdr, goal_km, hdg, turn, idx):
        """Shield for one aircraft: turn action of the policy (clipped) -> executed turn action. qdr: the reference
        bearing (route point or goal). The tests use the geometry of the last observation (areas, sector, other
        aircraft; own frame). Counts the decision in the flight statistics."""
        v2, g = self.v2, self._geom[a]
        G = float(v2["goal_offset_deg"])
        rs = self._route_stats.get(a, {})
        ow_turn = False                                # full turn of the one-way rule in progress
        if v2.get("mask_oneway_orbit", 0) and rs.get("orbit", 0) > 0:   # one-way rule: full turn before a passage
            rs["orbit"] -= 1
            turn = ((hdg + 60.0 - qdr + 180.0) % 360.0 - 180.0) / G
            ow_turn = True
        goal_rel = (qdr - hdg + 180.0) % 360.0 - 180.0
        cur_off = (hdg - qdr + 180.0) % 360.0 - 180.0
        req = float(turn) * G
        if v2.get("mask_mode", "ray") == "arc":        # predicted path with the BlueSky turn model (traffic.py)
            c = self._shield_inputs(a, idx, goal_km, goal_rel, cur_off, G)
            if int(v2.get("mask_orbit_break", 0)) > 0 and self._orbit_breaker(a, idx, c, req, ow_turn):
                turn, req = 0.0, 0.0                   # the request is the reference heading
            off, proj, fb = choose_offset_arc(c.geo, goal_rel, req, cur_off, G, v2["mask_dist_km"], _hm.STEP_DEG, c.tas,
                                              c.rate, c.goal_km, c.intr, c.pref_km, int(v2.get("mask_pref_req", 0)),
                                              float(v2.get("mask_deadend_km", 0.0)))
            if fb:                                     # trap: no grid heading passes the tests
                off = self._trap_fallback(a, idx, c, req, off)
        else:
            edges = mask_geometry(g["zones"], g["sector"], v2["mask_margin_km"])
            off, proj, fb = choose_offset(edges, goal_rel, req, cur_off, G, v2["mask_dist_km"], _hm.STEP_DEG, goal_km)
        st = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
        st["dec"] += 1
        if proj:
            st["proj"] += 1
            st["angle"] += abs(off - req)
            st["fb"] += int(fb)
        if proj and fb:                                # mask_trap_rules: this aircraft is in trap fallback now
            self._trap_last[a] = self._trap_step
            st["trap"] = st.get("trap", 0) + 1         # trap event of the flight
        return off / G if proj else float(turn)

    def _shield_inputs(self, a, idx, goal_km, goal_rel, cur_off, G):
        """The inputs of the heading tests for aircraft a (arc mode): static geometry, traffic, own speed and turn
        rate, and the angles of this decision."""
        import bluesky as bs
        v2, g = self.v2, self._geom[a]
        tas = max(float(bs.traf.tas[idx]), 1.0)
        phi = float(bs.traf.ap.turnphi[idx])
        bank = phi if phi > 1e-12 else float(bs.traf.ap.bankdef[idx])
        rate = float(np.degrees(9.80665 * np.tan(bank) / tas))
        if v2.get("mask_area_goal", 0):                # the real goal ends the path check; no shorter block distance
            gr = g.get("goal_real", g["goal"])
            geo = mask_polys(g["zones"], g["sector"], v2["mask_margin_km"], keep_inside=True,
                             cap=(float(gr[0]), float(gr[1]), _hm.CAP_KM))
            goal_km = np.inf
        else:
            geo = mask_polys(g["zones"], g["sector"], v2["mask_margin_km"])
        intr = None
        if v2.get("mask_intruders", 0):                # other aircraft: absolute velocity = relative + own (own frame)
            gs = float(bs.traf.gs[idx])
            vel = np.asarray(g["aircraft_vel"], dtype=np.float64).reshape(-1, 2) + np.array([gs, 0.0])
            intr = dict(pos=g["aircraft"], vel=vel, sep_km=_hm.INTR_NM * NM2KM, horizon_s=_hm.INTR_HORIZON_S,
                        near_km=float(v2.get("mask_near_nm", 0.0)) * NM2KM,
                        near_floor_km=float(v2.get("mask_near_floor_nm", 0.0)) * NM2KM)
            if v2.get("mask_intent", 0):               # intent sharing: tracks along the commanded headings
                intr["tracks"] = self._intent_tracks(idx, g, _hm.INTR_HORIZON_S)
                intr["fb_tracks"] = int(v2.get("mask_intent", 0)) >= 2
        return SimpleNamespace(geo=geo, intr=intr, tas=tas, rate=rate, goal_km=goal_km, goal_rel=goal_rel,
                               cur_off=cur_off, G=G, sep_km=intr["sep_km"] if intr is not None else 0.0,
                               pref_km=float(v2.get("mask_pref_nm", 0.0)) * NM2KM)

    def _grid_free(self, c):
        """Share of the grid headings that pass the static test and the traffic test (c: _shield_inputs)."""
        cand = np.linspace(-c.G, c.G, int(round(2.0 * c.G / _hm.STEP_DEG)) + 1)
        s_, p_ = offset_check(c.geo, c.goal_rel, cand, self.v2["mask_dist_km"], c.tas, c.rate, c.goal_km, c.intr)
        return float((s_ & (p_ >= c.sep_km)).mean())

    def _orbit_breaker(self, a, idx, c, req, ow_turn):
        """Limit-orbit breaker (mask_orbit_*, see rl_tf/heading_mask.py). Returns True when the request of this
        decision is the reference heading (offset 0). It can bring the route back and set the speed action +1."""
        import bluesky as bs
        v2, g = self.v2, self._geom[a]
        rs = self._route_stats.get(a, {})
        ob_n = int(v2.get("mask_orbit_break", 0))
        ob = self._orbit.setdefault(a, dict(run=0, d0=0.0, hold=0, sticky=False))
        st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
        gr_ = g.get("goal_real", g["goal"])
        d_real = float(np.hypot(gr_[0], gr_[1]))
        gf_ = []                                       # free-heading share of this decision, computed once if needed

        def ob_free():
            if not gf_:
                gf_.append(self._grid_free(c))
            return gf_[0] >= _hm.ORBIT_FREE_SHARE - 1e-9

        clear_km = float(v2.get("mask_orbit_clear_km", 0.0))   # no override with an aircraft this near
        pos_o = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        near_ok = not (clear_km > 0.0 and len(pos_o) and bool((np.hypot(pos_o[:, 0], pos_o[:, 1]) <= clear_km).any()))
        dl, deadline = float(v2.get("mask_orbit_deadline", 0.0)), False
        if dl > 0.0 and rs.get("hist"):                # the way left is long for the time left
            left_s = float(g.get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit)
            deadline = float(rs["hist"][-1]) * NM2KM > dl * left_s * max(float(bs.traf.gs[idx]), 50.0) / 1000.0
        ref = False
        if ow_turn:
            ob["run"] = 0
        elif ob["hold"] > 0:                           # hold: the request is the reference heading
            ob["hold"] -= 1
            ref = near_ok
        else:
            if abs(req) >= _hm.ORBIT_LIM_DEG and ob_free():
                if ob["run"] == 0:
                    ob["d0"] = d_real
                ob["run"] += 1
            else:
                ob["run"] = 0
            fire = ob["run"] >= ob_n and d_real > ob["d0"] - _hm.ORBIT_FALL_KM
            if ob["run"] >= ob_n and (fire and near_ok or not fire):
                ob["run"] = 0                          # a break, or the goal distance fell: the run starts again
            if not fire and int(v2.get("mask_orbit_guard", 0)) and rs.get("off") and ob_free():
                fire = True                            # at the source: the route is off and the headings are free
            if fire and near_ok:
                ob["hold"] = max(int(v2.get("mask_orbit_hold", 12)) - 1, 0)
                ob["sticky"] = True
                ref = True
                st0["obreak"] = st0.get("obreak", 0) + 1
                if rs.get("off"):                      # the route comes back: first option, new progress window
                    rs["off"], rs["opt"] = 0, 0
                    rs["hist"].clear()
                    st0["obroute"] = st0.get("obroute", 0) + 1
            elif ((int(v2.get("mask_orbit_sticky", 0)) and ob["sticky"]) or deadline) and near_ok and ob_free():
                ref = True                             # sticky / deadline: the reference heading while the way is free
                st0["obstick"] = st0.get("obstick", 0) + 1
        if deadline and near_ok:
            self._fb2_spd[a] = 1                       # and the higher speed (a trap fallback sets its own speed)
        return ref

    def _trap_fallback(self, a, idx, c, req, off):
        """Trap (no grid heading passes the tests): the heading offset to fly. off: the fallback offset of
        choose_offset_arc. Sets the speed action of this decision (self._fb2_spd) and the trap counts."""
        import bluesky as bs
        v2, g = self.v2, self._geom[a]
        geo, intr, tas, rate, goal_km, goal_rel, cur_off, G = c.geo, c.intr, c.tas, c.rate, c.goal_km, c.goal_rel, c.cur_off, c.G
        st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
        tight = int(v2.get("mask_tight", 0))
        t_off = None
        if tight == 1:                                 # headings that keep a free turning circle, before the fallback
            t_off = choose_tight(geo, goal_rel, req, cur_off, G, _hm.STEP_DEG, tas, rate, intr, c.pref_km)
        rules = int(v2.get("mask_trap_rules", 0)) if intr is not None else 0
        keep, gives_way = False, False
        if rules & 5:                                  # shared trap: another aircraft in trap fallback is near
            pos_ = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
            others_ = [k for k in range(bs.traf.ntraf) if k != idx]
            part = [k for m_, k in enumerate(others_) if m_ < len(pos_)
                    and self._trap_last.get(str(bs.traf.id[k]), -9) >= self._trap_step - 1
                    and float(np.hypot(pos_[m_, 0], pos_[m_, 1])) <= _hm.TRAP_PAIR_KM]
            first = all(idx < k for k in part)
            if part and first:                         # priority: keep the heading if it is statically free
                dk_ = min(float(v2["mask_dist_km"]), float(goal_km))
                pm_ = [m_ for m_, k in enumerate(others_) if k in part]     # the other aircraft must stay clear
                io_ = dict(intr, pos=np.delete(pos_, pm_, axis=0),
                           vel=np.delete(np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2), pm_, axis=0))
                if intr.get("tracks") is not None:
                    io_["tracks"] = np.delete(np.asarray(intr["tracks"], dtype=np.float64), pm_, axis=0)
                sep_o = float(_hm.separation_all(np.array([goal_rel + cur_off]), tas, rate, io_)[0]) \
                    if len(io_["pos"]) else np.inf
                if (rules & 1) and sep_o >= c.sep_km and \
                        _hm.free_path(geo if geo is not None else ([], None), np.array([goal_rel + cur_off]),
                                      tas, rate, dk_)[0] >= dk_:
                    keep = True
                    off = float(cur_off)
                    self._fb2_spd[a] = 0
                    st0["tkeep"] = st0.get("tkeep", 0) + 1
            elif part:
                gives_way = True
                st0["tyield"] = st0.get("tyield", 0) + 1
        if keep:
            pass
        elif t_off is None and v2.get("mask_fb2", 0) and rules:   # full circle and speed, with the trap ranks
            off, spd, lvl = choose_trap_fb3(geo, goal_rel, req, cur_off, v2["mask_dist_km"], _hm.STEP_DEG,
                                            tas, rate, goal_km, intr, _hm.FB2_DV_MS,
                                            los_first=bool(rules & 2), yield_slow=bool(rules & 4) and gives_way,
                                            los_km=float(v2.get("mask_trap_los_nm", 5.0)) * NM2KM)
            self._fb2_spd[a] = spd
            if lvl >= 1.0 and tight == 2:              # no free and separated heading: the weaker static test first
                t_off = choose_tight(geo, goal_rel, req, cur_off, G, _hm.STEP_DEG, tas, rate, intr,
                                     c.pref_km, full=True)
                if t_off is not None:
                    self._fb2_spd[a] = 0
            if t_off is None and lvl == 1.0:
                st0["tarea"] = st0.get("tarea", 0) + 1
        elif t_off is None and v2.get("mask_fb2", 0):   # full circle and speed (no trap ranks)
            off, spd = choose_trap_fb2(geo, goal_rel, req, cur_off, v2["mask_dist_km"], _hm.STEP_DEG,
                                       tas, rate, goal_km, intr, _hm.FB2_DV_MS)
            self._fb2_spd[a] = spd
            if tight == 2 and intr is not None:        # the full circle has no free heading: weaker static test
                s2, p2 = offset_check(geo, goal_rel, [off], v2["mask_dist_km"], tas, rate, goal_km, intr)
                if not (s2[0] and p2[0] >= c.sep_km):
                    t_off = choose_tight(geo, goal_rel, req, cur_off, G, _hm.STEP_DEG, tas, rate, intr,
                                         c.pref_km, full=True)
                    if t_off is not None:
                        self._fb2_spd[a] = 0
        if t_off is not None:
            off = t_off
            st0["tight"] = st0.get("tight", 0) + 1
        return off

    def _intent_tracks(self, idx, g, horizon_s):
        """Predicted tracks (own frame of aircraft idx, km) of the other aircraft, [M, P, 2] at t = ARC_DT_S * (1..P):
        a controlled aircraft turns from its heading toward its last commanded heading at its turn rate, then flies
        straight; any other aircraft keeps its current heading. Same order as g["aircraft"]."""
        import bluesky as bs
        from .heading_mask import ARC_DT_S
        P = int(np.ceil(horizon_s / ARC_DT_S))
        t = ARC_DT_S * np.arange(1, P + 1)
        h0 = np.deg2rad(float(bs.traf.hdg[idx]))
        others = [k for k in range(bs.traf.ntraf) if k != idx]
        pos = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        out = np.zeros((len(others), P, 2))
        intent = self._intent
        for m, k in enumerate(others):
            hk, v = float(bs.traf.hdg[k]), max(float(bs.traf.gs[k]), 1.0)
            tgt = intent.get(str(bs.traf.id[k]), hk)
            d = (tgt - hk + 180.0) % 360.0 - 180.0
            phi = float(bs.traf.ap.turnphi[k]); bank = phi if phi > 1e-12 else float(bs.traf.ap.bankdef[k])
            rate = float(np.degrees(9.80665 * np.tan(bank) / max(float(bs.traf.tas[k]), 1.0)))
            hh = np.deg2rad(hk + np.sign(d) * np.minimum(rate * (t - ARC_DT_S), abs(d)))   # heading in each step
            e = np.cumsum(np.sin(hh) * v * ARC_DT_S / 1000.0)
            n = np.cumsum(np.cos(hh) * v * ARC_DT_S / 1000.0)
            x = e * np.sin(h0) + n * np.cos(h0)        # world (east, north) -> own frame (x nose, y starboard)
            y = e * np.cos(h0) - n * np.sin(h0)
            out[m, :, 0] = pos[m, 0] + x
            out[m, :, 1] = pos[m, 1] + y
            if int(self.v2.get("mask_intent", 0)) >= 2:    # the aircraft is deleted when it reaches its goal
                gl = self.env.unwrapped._goal.get(str(bs.traf.id[k]))
                if gl is not None:
                    gk = to_own_frame(np.array([gl[0]]), np.array([gl[1]]), float(bs.traf.lat[idx]),
                                      float(bs.traf.lon[idx]), float(bs.traf.hdg[idx]))[0]
                    hit = np.hypot(out[m, :, 0] - gk[0], out[m, :, 1] - gk[1]) < _hm.CAP_KM
                    if hit.any():
                        out[m, int(hit.argmax()):, :] = 1.0e6
        return out

    def _plan_route(self, zones, g, margin, a):
        """route_plan for the geometry g of aircraft a, with the route options: mask_route_budget / mask_route_guard 2
        (options margin, margin / 2, margin / 4) and mask_route_oneway_km (one-way rule). route.LAST_REASON holds the
        reason of the plan that is returned. See rl_tf/heading_mask.py for each flag."""
        v2 = self.v2
        goal = (g["goal"][0], g["goal"][1])
        zones = list(zones)
        OW = float(v2.get("mask_route_oneway_km", 0.0))
        oneway = OW > 0.0
        gp, holds = [], []
        if oneway:
            if self._gaps is None:
                self._gaps = self._make_gaps(OW)
            o, gg = np.zeros((1, 2)), np.asarray(goal, dtype=np.float64).reshape(1, 2)
            gp = [to_own_frame(v[:, 0], v[:, 1], g["own_lat"], g["own_lon"], g["own_hdg"]) for v in self._gaps]
            holds = [bool(points_in_polygon(o, w)[0] or points_in_polygon(gg, w)[0]) for w in gp]
        f = float(v2.get("mask_route_budget", 0.0))
        options = f > 0.0 or int(v2.get("mask_route_guard", 1)) == 2
        st = self._route_stats.setdefault(a, dict(dec=0, via=0, off=0, hist=[]))
        reach, gs = np.inf, 150.0
        if options or oneway:
            import bluesky as bs
            idx = bs.traf.id2idx(a)
            gs = max(float(bs.traf.gs[idx]), 50.0) if idx >= 0 else 150.0
            if f > 0.0:
                reach = f * float(g.get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit) * gs / 1000.0

        def plan(more, commit):
            """((point, length), reason, path) for the areas plus the obstacles `more`."""
            if options:                                # route options 1 to 3: margin, margin / 2, margin / 4
                levels = [None, (zones + more, margin), (zones + more, 0.5 * margin), (zones + more, 0.25 * margin)]
                best, rejected, k0 = None, False, int(st.get("opt", 0))
                for k in range(k0, len(levels)):
                    if levels[k] is None:
                        continue
                    out = route_plan(levels[k][0], goal, levels[k][1], g["sector"])
                    why = _route.LAST_REASON[0]
                    if why in ("path", "direct"):
                        if out[1] <= reach:
                            if commit and rejected:    # an earlier option was too long: no way back in this flight
                                st["opt"] = k
                            if commit:
                                st["cross_n"] = 0
                            return out, why, _route.LAST_PATH[0]
                        rejected = True
                        if best is None or out[1] < best[0][1]:
                            best = (out, why, k, _route.LAST_PATH[0])
                if best is not None:                   # nothing fits: the shortest plan
                    if commit:
                        st["opt"] = best[2]
                        doom = int(v2.get("mask_area_goal", 0)) >= 2 and f > 0.0 and a in self._goal_fix and \
                            best[0][1] > float(v2.get("mask_cross_share", _hm.CROSS_SHARE)) * reach / f
                        st["cross_n"] = st.get("cross_n", 0) + 1 if doom else 0
                        if doom and st["cross_n"] > int(v2.get("mask_cross_persist", 0)):
                            self._goal_fix[a]["cross"] = True      # the goal cannot be reached in time: cross (see _add_geometry)
                    return best[0], best[1], best[3]
            out = route_plan(zones + more, goal, margin, g["sector"])
            return out, _route.LAST_REASON[0], _route.LAST_PATH[0]

        out, why, path = plan([], True)
        if oneway:
            now = float(self.env.unwrapped.sim_time)
            cl = self._passage_claims(path, gp, g, now, gs)
            avoid = [k for k in self._must_yield(a, cl) if not holds[k]]
            if avoid:
                out2, why2, path2 = plan([gp[k] for k in avoid], False)
                if why2 in ("path", "direct") and out2[1] <= min(reach, 2.0 * out[1] + 50.0):
                    out, why, path = out2, why2, path2
                    cl = self._passage_claims(path, gp, g, now, gs)
                    st["n_yield"] = st.get("n_yield", 0) + 1
                else:
                    noalt = any(k in cl and not cl[k][3] for k in avoid)      # must yield, no other route
                    if noalt and st.get("orbit", 0) <= 0 and st.get("orbit_n", 0) < int(v2.get("mask_oneway_orbit", 0)):
                        eta = min(cl[k][0] - now for k in avoid if k in cl and not cl[k][3])
                        if 80.0 <= eta <= 500.0:       # one full turn before the passage (2026-11-25)
                            st["orbit"], st["orbit_n"] = _hm.ORBIT_STEPS, st.get("orbit_n", 0) + 1
            self._claims[a] = cl
        _route.LAST_REASON[0] = why
        return out

    def _passage_claims(self, path, gp, g, now, gs):
        """{passage index: (time in, time out, direction deg, inside now)} for the path [P, 2] (own frame, km)."""
        from shapely.geometry import LineString, Polygon, Point
        out = {}
        if path is None or len(path) < 2 or not gp:
            return out
        line = LineString(np.asarray(path, dtype=np.float64))
        for k, w in enumerate(gp):
            inter = line.intersection(Polygon(w))
            if inter.is_empty:
                continue
            pts = []
            for q in (inter.geoms if hasattr(inter, "geoms") else [inter]):
                if q.geom_type == "LineString":
                    pts += list(q.coords)
            if len(pts) < 2:
                continue
            s_ = [line.project(Point(p)) for p in pts]
            s_in, s_out = min(s_), max(s_)
            if s_out - s_in < 1.0 or s_in > 250.0:
                continue
            p_in, p_out = line.interpolate(s_in), line.interpolate(s_out)
            ang = (float(g["own_hdg"]) + float(np.degrees(np.arctan2(p_out.y - p_in.y, p_out.x - p_in.x)))) % 360.0
            out[k] = (now + 1000.0 * s_in / gs, now + 1000.0 * s_out / gs, ang, bool(s_in < 1e-6))
        return out

    def _must_yield(self, a, cl):
        """One-way rule: the passages (indices) that aircraft a must leave to another aircraft; see heading_mask.py."""
        mine, new, out = self._yield.get(a, set()), set(), []
        alive = set(self.agents)
        for k, (tin, tout, ang, inside) in cl.items():
            for b, clb in self._claims.items():
                if b == a or b not in alive or k not in clb:
                    continue
                tin_b, tout_b, ang_b, inside_b = clb[k]
                if abs((ang - ang_b + 180.0) % 360.0 - 180.0) < 100.0:
                    continue                           # same direction: no rule
                buf = _hm.ONEWAY_BUFFER_S + (120.0 if (k, b) in mine else 0.0)
                if tin > tout_b + buf or tin_b > tout + buf:
                    continue                           # not in the passage at the same time
                if (k, a) in self._yield.get(b, ()):
                    continue                           # the other aircraft already leaves this passage to a
                elif (k, b) in mine:
                    y = True
                elif inside != inside_b:
                    y = inside_b
                elif abs(tin - tin_b) > 5.0:
                    y = tin_b < tin
                else:
                    y = str(b) < str(a)
                if y:
                    new.add((k, b))
                    out.append(k)
        self._yield[a] = new
        return sorted(set(out))

    def _make_gaps(self, W):
        """Narrow passages of the scenario as polygons [V, 2] (lat, lon): the zone within W / 2 km of two areas, and the
        zone within W / 2 km of an area and of the sector edge (inside the sector). Convex hulls, few corners."""
        from shapely.geometry import Polygon
        sc = self.env.unwrapped.scenario
        c0, c1 = float(sc.center[0]), float(sc.center[1])
        loc = lambda ll: to_own_frame(np.asarray(ll)[:, 0], np.asarray(ll)[:, 1], c0, c1, 0.0)   # x north, y east (km)
        areas = [Polygon(loc(z.vertices)).buffer(0) for z in sc.obstacles]
        sec = Polygon(loc(sc.sector)).buffer(0)
        band = sec.difference(sec.buffer(-0.5 * W))
        grown = [p.buffer(0.5 * W) for p in areas]
        parts = []
        for i in range(len(areas)):
            for j in range(i + 1, len(areas)):
                parts.append(grown[i].intersection(grown[j]))
            parts.append(grown[i].intersection(band))
        out = []
        for p in parts:
            for q in (list(p.geoms) if hasattr(p, "geoms") else [p]):
                if q.is_empty or q.geom_type != "Polygon" or q.area < 10.0:
                    continue
                h = np.asarray(q.convex_hull.simplify(1.0).exterior.coords, dtype=np.float64)[:-1]
                if len(h) >= 3:
                    out.append(np.stack([c0 + h[:, 0] / DEG2KM, c1 + h[:, 1] / (DEG2KM * np.cos(np.deg2rad(c0)))], axis=1))
        return out

    def _zones_outside(self, zones):
        """mask_area_goal: the areas that do not hold the own aircraft (the route plans around the others)."""
        if not self.v2.get("mask_area_goal", 0):
            return zones
        o = np.zeros((1, 2))
        return [z for z in zones if not points_in_polygon(o, np.asarray(z, dtype=np.float64).reshape(-1, 2))[0]]

    def _goal_fix_for(self, a, goal, sc):
        """mask_area_goal, once per flight: {"exempt": indices of the areas that hold the goal deeper than
        GOAL_DEEP_KM (left out for this aircraft), "eff": (lat, lon) approach point or None}."""
        fx = self._goal_fix.get(a)
        if fx is not None:
            return fx
        fx = dict(exempt=set(), eff=None)
        o = np.zeros((1, 2))
        for i, z in enumerate(sc.obstacles):
            v = to_own_frame(np.asarray(z.vertices)[:, 0], np.asarray(z.vertices)[:, 1], goal[0], goal[1], 0.0)
            p, d = v, np.roll(v, -1, axis=0) - v           # nearest boundary point to the goal (origin)
            s_ = np.clip(-(p * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
            q = p + s_[:, None] * d
            k = int(np.linalg.norm(q, axis=1).argmin())
            b, dist = q[k], float(np.linalg.norm(q[k]))
            inside = bool(points_in_polygon(o, v)[0])
            new = None
            if inside and dist > _hm.GOAL_DEEP_KM:
                fx["exempt"].add(i)
            elif inside:                                   # approach point outside the area, inside the capture circle
                n = b / max(dist, 1e-6)
                new = b + n * min(_hm.GOAL_NEAR_KM, 4.0 - dist)
            elif dist < _hm.GOAL_NEAR_KM:                  # goal just outside: move the approach point away
                n = -b / max(dist, 1e-6)
                new = b + n * _hm.GOAL_NEAR_KM
            if new is not None and fx["eff"] is None:      # x = north, y = east (km) from the goal
                fx["eff"] = (goal[0] + new[0] / DEG2KM, goal[1] + new[1] / (DEG2KM * np.cos(np.deg2rad(goal[0]))))
        self._goal_fix[a] = fx
        return fx

    def step(self, actions):
        env_acts = self.env_action(actions)
        obs, rew, term, trunc, infos = self.env.step(env_acts)
        self.agents = list(self.env.agents)
        self._add_geometry(obs)
        self._route_obs(obs)
        v2 = self.v2
        rw, out_rew = self.rw, {}
        for a in obs:
            i, p = infos[a], self._prev[a]
            t, zone, ext = float(i["flight_time"]), float(i["restricted_area_events"]), float(i["sector_exit_events"])
            ex = self.last_exec                       # heading mask on: the executed turn action
            turn = float(ex[a][0]) if ex and a in ex else float(actions[a][0])
            intr = float(i["intrusion_events"])
            # The goal of the observation: the route point while --mask-route-obs is on (the heading penalty then
            # rewards following the route; the route models were trained so).
            gx, gy = obs[a][GEOM_KEY]["goal"]                          # own frame: origin = own aircraft, x = nose
            goal_km = float(np.hypot(gx, gy))
            cos_psi = float(gx) / goal_km if goal_km > 1e-9 else 1.0
            out_rew[a] = (float(rew[a]) + rw["time_penalty"] * (t - p["t"])
                          + rw["goal_distance_penalty"] * goal_km * (t - p["t"])
                          + rw["heading_penalty"] * (1.0 - cos_psi) * (t - p["t"])
                          + rw["zone_entry_penalty"] * (zone - p["zone"])
                          + rw["sector_exit_event_penalty"] * (ext - p["exit"])
                          + rw["intrusion_event_penalty"] * (intr - p["intr"])
                          + rw["turn_change_penalty"] * abs(turn - p["turn"]))
            if v2["cpa_margin_penalty"] < 0.0:
                out_rew[a] += v2["cpa_margin_penalty"] * (t - p["t"]) * cpa_margin_cost(
                    obs[a][GEOM_KEY], v2["cpa_margin_nm"] * NM2KM, v2["cpa_horizon_s"])
            if v2["zone_margin_penalty"] < 0.0:
                out_rew[a] += v2["zone_margin_penalty"] * (t - p["t"]) * zone_margin_cost(
                    obs[a][GEOM_KEY], v2["zone_buffer_km"])
            if v2["timeout_penalty"] < 0.0 and trunc[a] and not term[a] and float(i["waypoint_reached"]) < 1.0:
                out_rew[a] += v2["timeout_penalty"]
            p.update(t=t, zone=zone, exit=ext, turn=turn, intr=intr)
        if self.extra_info:
            for a in obs:
                infos[a] = {**infos[a], **self._start_info.get(a, {})}
        if self.v2["action_map"] != "rel":             # command guards of env_action (not scored)
            for a in obs:
                infos[a] = {**infos[a], **{k: float(v) for k, v in self._cmd_stats[a].items()}}
        if self.v2["heading_mask"]:                    # mask statistics of the flight so far (not scored)
            for a in obs:
                st = self._mask_stats.get(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                infos[a] = {**infos[a], "mask_decisions": float(st["dec"]), "mask_projected": float(st["proj"]),
                            "mask_angle_sum_deg": float(st["angle"]), "mask_fallbacks": float(st["fb"]),
                            "trap_events": float(st.get("trap", 0)),
                            "trap_keep": float(st.get("tkeep", 0)), "trap_yield": float(st.get("tyield", 0)),
                            "trap_area": float(st.get("tarea", 0))}
                if v2.get("mask_orbit_break", 0):
                    infos[a].update(orbit_breaks=float(st.get("obreak", 0)), orbit_route_on=float(st.get("obroute", 0)),
                                    orbit_sticky=float(st.get("obstick", 0)))
                if int(v2.get("mask_area_goal", 0)) >= 2 or v2.get("mask_rescue", 0.0):   # crossings (not scored)
                    fx_ = self._goal_fix.get(a, {})
                    infos[a].update(area_cross=float(bool(fx_.get("crossed"))),
                                    goal_rescue=float(bool(fx_.get("crossed") and fx_.get("rescue"))))
        if self.v2.get("mask_route", 0):              # route statistics of the flight so far (not scored)
            for a in obs:
                rs = self._route_stats.get(a, {})
                infos[a] = {**infos[a], "route_via": float(rs.get("via", 0)),
                            "route_off": float(rs.get("off", 0) or rs.get("n_off", 0) > 0),
                            "route_n_off": float(rs.get("n_off", 0)),
                            **{f"route_why_{k}": float(v) for k, v in rs.get("why", {}).items()}}
        return obs, out_rew, {a: bool(term[a]) for a in obs}, {a: bool(trunc[a]) for a in obs}, infos

    def _add_geometry(self, obs):
        """Add the exact simulator geometry for the lidar (own frame, km) to each observation (key GEOM_KEY).
        An aircraft that BlueSky has deleted (waypoint reached) keeps its last geometry."""
        import bluesky as bs
        inner = self.env.unwrapped
        sc = inner.scenario
        for a, o in obs.items():
            idx = bs.traf.id2idx(a)
            if idx < 0:
                o[GEOM_KEY] = self._geom[a]
                continue
            lat0, lon0, hdg = float(bs.traf.lat[idx]), float(bs.traf.lon[idx]), float(bs.traf.hdg[idx])
            frame = lambda ll: to_own_frame(np.asarray(ll)[:, 0], np.asarray(ll)[:, 1], lat0, lon0, hdg)
            others = np.arange(bs.traf.ntraf) != idx
            h = np.deg2rad(hdg)                        # velocity of the others minus the own velocity, own frame, m/s
            ve, vn = bs.traf.gseast[others] - bs.traf.gseast[idx], bs.traf.gsnorth[others] - bs.traf.gsnorth[idx]
            vel = np.stack([ve * np.sin(h) + vn * np.cos(h), ve * np.cos(h) - vn * np.sin(h)], axis=-1).reshape(-1, 2)
            goal = inner._goal[a]
            t_now = float(inner.sim_time)
            zones = [frame(z.vertices) for z in sc.obstacles]
            goal_real = goal
            if self.v2.get("mask_area_goal", 0):           # areas that hold the goal; approach point
                fx = self._goal_fix_for(a, goal, sc)
                if fx.get("cross") and not fx.get("crossed"):     # last resort: leave out the areas on the straight line
                    from .route import segments_free
                    gq = frame([goal])[0].reshape(1, 2)
                    n_ex = len(fx["exempt"])
                    for i, z in enumerate(zones):
                        zz = np.asarray(z, dtype=np.float64).reshape(-1, 2)
                        if not segments_free(np.zeros((1, 2)), gq, zz, np.roll(zz, -1, axis=0))[0] or \
                                points_in_polygon(gq, zz)[0]:
                            fx["exempt"].add(i)
                    if fx.get("rescue") and len(fx["exempt"]) == n_ex:   # goal rescue: no area on the line, the
                        fx["cross"] = fx["rescue"] = False               # test stays active for later decisions
                    else:
                        fx["crossed"] = True
                        if fx.get("rescue"):           # goal rescue: the route comes back (first option, new window)
                            rs = self._route_stats.get(a)
                            if rs is not None and rs.get("off"):
                                rs["off"], rs["opt"] = 0, 0
                                rs["hist"].clear()
                zones = [z for i, z in enumerate(zones) if i not in fx["exempt"]]
                goal = fx["eff"] or goal
            g = dict(zones=zones, sector=frame(sc.sector), goal_real=frame([goal_real])[0],
                     aircraft=to_own_frame(bs.traf.lat[others], bs.traf.lon[others], lat0, lon0, hdg).reshape(-1, 2),
                     aircraft_vel=vel, goal=frame([goal])[0], goal_radius=float(inner.distance_margin),
                     own_lat=lat0, own_lon=lon0, own_hdg=hdg,
                     time_left=float(np.clip(1.0 - t_now / float(inner.episode_time_limit), 0.0, 1.0)),
                     aircraft_ids=[str(c) for c in np.asarray(bs.traf.id)[others]])   # callsigns, same order as aircraft
            self._geom[a] = o[GEOM_KEY] = g

    def _route_obs(self, obs):
        """mask_route_obs (2026-11-24): while the route is active, the policy sees the route point as its goal (drift,
        waypoint distance, goal point of the geometry). Before, the observation showed the real goal while the action
        reference was the route bearing, so the policy turned back toward the goal and undid the route. The real goal
        stays in self._geom (route planner, mask, scoring)."""
        v2 = self.v2
        if not (v2.get("mask_route_obs", 0) and v2.get("mask_route", 0)):
            return
        for a, o in obs.items():
            st = self._route_stats.get(a, {})
            g = o.get(GEOM_KEY)
            if g is None or st.get("off", 0):
                continue
            gx, gy = g["goal"]
            (nx, ny), plen = self._plan_route(self._zones_outside(g["zones"]), g, float(v2["mask_route_km"]), a)
            if abs(nx - gx) < 1e-9 and abs(ny - gy) < 1e-9:
                continue
            if int(v2.get("mask_route_obs", 0)) == 2:  # 2: same direction, at the remaining path length (the policy
                rr = float(np.hypot(nx, ny))           # keeps its "goal still far" behaviour near traffic)
                if rr > 1e-6 and plen > rr:
                    nx, ny = nx * plen / rr, ny * plen / rr
            g2 = dict(g, goal=np.array([nx, ny], dtype=np.float64))
            o[GEOM_KEY] = g2
            rel = float(np.arctan2(ny, nx))          # bearing of the route point from the nose, + = starboard
            dg = float(np.hypot(gx, gy))
            if "cos_drift" in o:
                shape = np.asarray(o["cos_drift"]).shape
                o["cos_drift"] = np.full(shape, np.cos(rel))
                o["sin_drift"] = np.full(shape, -np.sin(rel))   # drift = own heading - bearing
            if "waypoint_distance" in o and dg > 1e-6:
                wd = np.asarray(o["waypoint_distance"], dtype=np.float64)
                o["waypoint_distance"] = wd * (float(np.hypot(nx, ny)) / dg)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class ObsBuilder:
    """Frame stack of one aircraft: K frames of (own state, lidar scan), oldest first.
    At reset the older frames are zeros and the first observation is the newest frame
    (supersuit frame_stack_v1, as in the reference)."""

    def __init__(self, lidar, history=4):
        self.lidar, self.k = lidar, history
        self.frames = deque(maxlen=history)

    def reset(self, obs):
        f = (own_state(obs, (0.0, 0.0), self.lidar.zone_flag), self.lidar.scan(obs))
        z = (np.zeros_like(f[0]), np.zeros_like(f[1]))
        self.frames.clear()
        self.frames.extend([z] * (self.k - 1) + [f])
        self.ac = self.lidar.aircraft_tokens(obs) if self.lidar.ac_tokens else None
        self.zone = self.lidar.zone_tokens_vec(obs) if self.lidar.zone_tokens else None
        h = self.lidar.act_tokens                      # last H actions, oldest first; an empty row has flag 0
        self.acts = deque([(0.0, 0.0, 0.0)] * h, maxlen=h) if h else None
        self.edge = self.lidar.edge_tokens_vec(obs) if self.lidar.edge_tokens else None
        self.map = self.lidar.map_vec(obs) if self.lidar.map_px else None

    def push(self, obs, action):
        self.frames.append((own_state(obs, action, self.lidar.zone_flag), self.lidar.scan(obs)))
        self.ac = self.lidar.aircraft_tokens(obs) if self.lidar.ac_tokens else None
        self.zone = self.lidar.zone_tokens_vec(obs) if self.lidar.zone_tokens else None
        self.edge = self.lidar.edge_tokens_vec(obs) if self.lidar.edge_tokens else None
        self.map = self.lidar.map_vec(obs) if self.lidar.map_px else None
        if self.acts is not None:
            self.acts.append((float(action[0]), float(action[1]), 1.0))

    def get(self):
        """state [K * 7] (K * 8 with the inside-zone flag), lidar [K * 3, n_rays] (K * 4 with the speed channel)."""
        state = [f[0] for f in self.frames]
        if self.ac is not None:                        # aircraft tokens of the newest frame, at the end of the state
            state.append(self.ac)
        if self.zone is not None:                      # restricted-area tokens and the goal token of the newest frame
            state.append(self.zone)
        if self.acts is not None:                      # H rows of (turn, speed), then H flags
            a = np.asarray(self.acts, dtype=np.float32)
            state.append(np.concatenate([a[:, :ACT_FEATURES].reshape(-1), a[:, ACT_FEATURES]]))
        if self.edge is not None:                      # sector-edge tokens of the newest frame
            state.append(self.edge)
        if self.map is not None:                       # map block of the newest frame: time left, then the image
            state.append(self.map)
        return (np.concatenate(state), np.concatenate([f[1] for f in self.frames], axis=0))


def obs_dims(lidar_cfg, history):
    tok = {k: int(lidar_cfg.get(k, 0)) for k in ["ac_tokens", "zone_tokens", "act_tokens", "edge_tokens", "ac_cpa",
                                                 "map_px", "route_token"]}   # values at the end of the state
    return dict(state_dim=state_dim(lidar_cfg.get("zone_flag", True)) * history + extra_dim(**tok), **tok,
                lidar_ch=(N_CHANNELS + int(bool(lidar_cfg.get("speed", False)))) * history, n_rays=lidar_cfg["n_rays"])


def metrics_row(info, ep_return):
    """One result row of a flight: the official metrics, the return, and every other number in the info (start
    geometry, shield and route counts; not scored). A new count needs no change here."""
    row = {k: float(info.get(k, 0.0)) for k in METRIC_KEYS}
    row["ep_return"] = float(ep_return)
    if "mask_decisions" in info:                       # heading mask on: two derived values
        proj = float(info["mask_projected"])
        row.update(mask_proj_share=proj / max(float(info["mask_decisions"]), 1.0),
                   mask_mean_angle_deg=float(info["mask_angle_sum_deg"]) / max(proj, 1.0))
    if "route_via" in info:                            # route on: each reason has a value
        row.update({f"route_why_{k}": 0.0 for k in ("direct", "path", "near_fail", "no_path", "inside")})
    row.update({k: float(v) for k, v in info.items()
                if k not in METRIC_KEYS and k not in ROW_SKIP and isinstance(v, (int, float, np.number))})
    return row


def rollout_episode(env, policy_fn, seed, lidar, history, max_steps=400):
    """One episode. policy_fn(raw obs by id, (state, lidar) by id) -> action by id. Returns the metric rows by id."""
    obs = env.reset(seed=seed)
    builders = {a: ObsBuilder(lidar, history) for a in obs}
    for a in obs:
        builders[a].reset(obs[a])
    ret, rows, steps = {a: 0.0 for a in obs}, {}, 0
    while env.agents and steps < max_steps:
        live = list(env.agents)
        acts = policy_fn({a: obs[a] for a in live}, {a: builders[a].get() for a in live})
        obs, rew, term, trunc, infos = env.step(acts)
        steps += 1
        done_acts = getattr(env, "last_exec", None) or acts     # heading mask on: the executed actions
        for a in live:
            ret[a] += rew[a]
            builders[a].push(obs[a], done_acts[a])
            if term[a] or trunc[a]:
                rows[a] = metrics_row(infos[a], ret[a])
    return rows
