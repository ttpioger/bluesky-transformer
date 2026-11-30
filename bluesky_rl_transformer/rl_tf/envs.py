"""Environment side: reward, frame stack, and a pool of environment processes.

The BlueSky environment code and its metrics are not changed. Reward weights go in through the
environment constructor. The time term, the event terms and the turn-change term are added here.
BlueSky allows one environment per process, so the pool has one process per environment.
"""
from __future__ import annotations
import os
from collections import deque
import multiprocessing as mp
import numpy as np
from .lidar import (Lidar, own_state, state_dim, extra_dim, N_CHANNELS, ACT_FEATURES, DIST_NORM_KM, GEOM_KEY, NM2KM,
                    to_own_frame, inflate_polygon, zone_distance)
from .heading_mask import MASK_DEFAULTS, mask_geometry, choose_offset, mask_polys, choose_offset_arc, choose_trap_fb2, \
    speed_option, offset_check, choose_tight
from . import heading_mask as _hm
from .lidar import points_in_polygon, DEG2KM
from .route import route_plan
from . import route as _route
from .route import route_point
ROUTE_WINDOW = 60            # decisions (10 s each) of the route progress guard (30 switched off 25 % of the flights)
ROUTE_OFF_SPEED_KMS = 0.15   # mask_route_off_penalty: closing speed to the goal that counts as full progress
ROUTE_MIN_PROGRESS_NM = 3.0  # least fall of the goal distance over that window, else the route goes off

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # no window for rgb_array rendering

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time",
               "restricted_area_events", "time_in_restricted_area",
               "sector_exit_events", "time_outside_sector"]
# Single agent only (2026-11-13), NOT official metrics: the official metrics count an intrusion at reset when another
# aircraft is already within 5 NM. These keys leave such start intrusions out (see track_start_intrusions).
START_KEYS = ["start_intrusions", "intrusion_events_no_start", "intrusion_time_no_start"]
ROW_SKIP = ("total_reward", "mask_angle_sum_deg", "cat_end")   # info numbers that metrics_row does not copy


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


def track_start_intrusions(inner):
    """Wrap the metric methods of the single-agent competition environment `inner` (no change to its metrics).
    A start intrusion: another aircraft within the intrusion distance at the reset sample (t = 0). It stays left out
    until that aircraft leaves the intrusion distance; a later new intrusion with the same aircraft counts.
    Returns the live dict {start_intrusions, intrusion_events_no_start, intrusion_time_no_start} of the flight."""
    init0, upd0 = inner._init_metrics, inner._update_metrics
    out = {k: 0 for k in START_KEYS}
    st = {"first": True, "start": set(), "counted": set()}

    def init(ac_id):
        init0(ac_id)
        out.update(start_intrusions=0, intrusion_events_no_start=0, intrusion_time_no_start=0.0)
        st.update(first=True, start=set(), counted=set())

    def update(ac_id, dt=None):
        upd0(ac_id, dt)
        now = set(inner._intruders_in_intrusion)
        if st["first"]:                                # the reset sample
            st["first"], st["start"] = False, now
            out["start_intrusions"] = len(now)
            return
        st["start"] &= now                             # a start intrusion ends when that aircraft goes out
        counted = now - st["start"]
        out["intrusion_events_no_start"] += len(counted - st["counted"])
        out["intrusion_time_no_start"] += len(counted) * (inner.sim_dt if dt is None else dt)
        st["counted"] = counted

    inner._init_metrics, inner._update_metrics = init, update
    return out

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

# Reward presets (--reward-preset). "friend": the reward that a friend of the user uses (user, 2026-11-11):
# r_t = -sum over the simulated seconds k of the step (100 x1_k + 10 x2_k + 10 x3_k + 1 (1 - cos psi_t) + 0.1),
# x1 = aircraft within 5 NM, x2 = in a restricted area, x3 = outside the sector, psi = angle between the
# heading and the bearing to the waypoint at the end of the step. All other terms are 0.
REWARD_PRESETS = {
    "friend": dict(drift_penalty=0.0, time_penalty=-0.1, intrusion_penalty=-100.0, restricted_penalty=-10.0,
                   sector_exit_penalty=-10.0, zone_entry_penalty=0.0, sector_exit_event_penalty=0.0,
                   turn_change_penalty=0.0, goal_distance_penalty=0.0, heading_penalty=-1.0,
                   intrusion_event_penalty=0.0),
    # "los" (user, 2026-11-11): loss of separation (LoS = another aircraft within 5 NM) -0.5 per second and
    # -3 per event, no-fly zone -0.3 per second and -2 per entry, outside the sector -0.2 per second,
    # time -0.015 per second. The user gave no other term, so all other terms are 0.
    "los": dict(drift_penalty=0.0, time_penalty=-0.015, intrusion_penalty=-0.5, restricted_penalty=-0.3,
                sector_exit_penalty=-0.2, zone_entry_penalty=-2.0, sector_exit_event_penalty=0.0,
                turn_change_penalty=0.0, goal_distance_penalty=0.0, heading_penalty=0.0,
                intrusion_event_penalty=-3.0)}
assert all(set(v) == set(REWARD_DEFAULTS) for v in REWARD_PRESETS.values())
REWARD_HELP = dict(
    drift_penalty="Per radian of drift, per step.",
    time_penalty="Per second flown (delta of the flight_time metric).",
    intrusion_penalty="Per second in intrusion.", restricted_penalty="Per second in a no-fly zone.",
    sector_exit_penalty="Per second outside the sector.",
    zone_entry_penalty="Once per entry into a no-fly zone.",
    sector_exit_event_penalty="Once per exit from the sector.",
    turn_change_penalty="Per unit of change of the turn action between two steps (give a negative value).",
    goal_distance_penalty="Per second flown and per km of distance to the goal (distance after the step).",
    heading_penalty="Per second flown, times (1 - cos psi); psi = angle between the heading and the bearing "
                    "to the goal after the step.",
    intrusion_event_penalty="Once per start of an intrusion (another aircraft comes within 5 NM).")


def add_reward_args(p):
    for k, v in REWARD_DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=float, default=None,
                       help=f"{REWARD_HELP[k]} Default: {v}, or the preset value.")
    p.add_argument("--reward-preset", choices=["none"] + list(REWARD_PRESETS), default="none",
                   help="A preset sets all reward weights. A weight flag that you give overrides the preset.")


def check_reward(rw):
    """Hard constraint: every reward weight is zero or negative, so the reward of each step is <= 0."""
    bad = {k: v for k, v in rw.items() if v > 0.0}
    if bad:
        raise ValueError(f"the reward has only negative terms; positive weights are not allowed: {bad}")
    return rw


# v2 options (2026-11-19, single agent rebuild). Defaults = the baseline behaviour (no change).
# action_map "goal": the turn action a in [-1, 1] commands the heading (bearing to the goal + a * goal_offset_deg).
#   The wrapper sends the heading change to that target, clipped to +-d_heading of the environment (default 45 deg,
#   constructor unchanged; the aircraft turns less than 45 deg in a 10 s decision). "rel": the action of the env.
# cpa_margin_penalty: per second, times max over the other aircraft of (1 - d_cpa / margin) (0 when d_cpa >= margin);
#   d_cpa = closest distance on straight lines within cpa_horizon_s. Margin = cpa_margin_nm (5 NM = separation).
# zone_margin_penalty: per second, times (1 - d_zone / zone_buffer_km) (0 when d_zone >= buffer; 1 inside a zone).
# Both margin weights are <= 0 (the reward has only negative terms).
# timeout_penalty (2026-11-20): <= 0, added once when a flight ends at the time limit with the goal not reached
#   (a clean flight needs the goal; before, the time limit had no cost of its own). 0 = off.
# skip_start_events (2026-11-20, single agent): 1 = the event penalties leave out what exists at the reset sample and
#   cannot be avoided: intrusions with aircraft already within 5 NM (until that aircraft goes out of 5 NM) and a
#   start inside a restricted area or outside the sector. The per-second penalties stay (the policy can shorten that
#   time). The scored metrics do not change. 0 = as before.
# heading_mask (2026-11-21, action_map "goal" only): see rl_tf/heading_mask.py. 0 = off (behaviour as before).
V2_DEFAULTS = dict(action_map="rel", goal_offset_deg=90.0, cpa_margin_penalty=0.0, cpa_margin_nm=7.5,
                   cpa_horizon_s=120.0, zone_margin_penalty=0.0, zone_buffer_km=10.0, timeout_penalty=0.0,
                   skip_start_events=0, **MASK_DEFAULTS)


def cat_prob_at(env_steps, start, end, ramp_steps):
    """Random CaT schedule (2026-11-19): linear from start to end over ramp_steps env steps, then end."""
    if ramp_steps <= 0:
        return float(end)
    f = min(1.0, max(0.0, env_steps / float(ramp_steps)))
    return float(start + (end - start) * f)


def v2_kwargs(c):
    """v2 options from a dict of run arguments (old checkpoints: the defaults)."""
    c = c if isinstance(c, dict) else vars(c)
    out = {k: (c.get(k) if c.get(k) is not None else v) for k, v in V2_DEFAULTS.items()}
    if out["action_map"] not in ("rel", "goal"):
        raise ValueError(f"action_map must be rel or goal, got {out['action_map']}")
    if out["cpa_margin_penalty"] > 0.0 or out["zone_margin_penalty"] > 0.0:
        raise ValueError("the margin penalties must be <= 0 (the reward has only negative terms)")
    if out.get("mask_proj_penalty", 0.0) > 0.0 or out.get("mask_fallback_penalty", 0.0) > 0.0:
        raise ValueError("mask_proj_penalty and mask_fallback_penalty must be <= 0")
    if out["timeout_penalty"] > 0.0:
        raise ValueError("timeout_penalty must be <= 0 (the reward has only negative terms)")
    if out["heading_mask"] and out["action_map"] != "goal":
        raise ValueError("heading_mask needs action_map goal")
    if out["mask_route"] and out["action_map"] != "goal":
        raise ValueError("mask_route needs action_map goal")
    if out["heading_mask"] and (out["mask_step_deg"] <= 0.0 or out["mask_dist_km"] < 0.0 or out["mask_margin_km"] < 0.0):
        raise ValueError("mask_step_deg must be > 0; mask_dist_km and mask_margin_km must be >= 0")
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


def reward_kwargs(args):
    base = REWARD_PRESETS.get(getattr(args, "reward_preset", "none"), REWARD_DEFAULTS)
    for k, v in base.items():                    # order: given flag, preset, default. The result goes into
        if getattr(args, k) is None:             # args, so that the checkpoint holds the weights in use.
            setattr(args, k, v)
    return {k: getattr(args, k) for k in REWARD_DEFAULTS}


class FlightEnv:
    """One interface for the single-agent and the multi-agent competition environment.

    reset(seed) -> {id: obs}. step({id: action}) -> obs, reward, terminated, truncated, info (dicts by id).
    `agents` is the list of live aircraft ids after the call. `ids` is the fixed list of all ids.
    """

    def __init__(self, setting="multi", n_agents=2, render_mode=None, env_kw=None, zone_margin_km=0.0, v2=None,
                 cat_penalty=0.0, cat_seed=None, fast_metrics=False, **reward):
        """env_kw (2026-11-19): extra constructor arguments of the competition environment that the rules permit
        (action_frequency, d_heading, d_speed). zone_margin_km: the restricted areas in the geometry of the
        observation are grown by this margin (test-time option; the scored metrics use the real areas).
        v2 (2026-11-19): see V2_DEFAULTS; None = the defaults (baseline behaviour).
        cat_penalty (training only, single agent): < 0 ends the flight at the first avoidable violation (a new
        intrusion that is not a start intrusion, a restricted-area entry, a sector exit) with this reward added.
        0 = off. The scored metrics are not changed.
        cat_prob (2026-11-19, set with set_cat_prob; default 1.0): probability that a violation ends the flight
        (random CaT, after Chane-Sane et al. 2024, arXiv:2403.18765). 1.0 = always (no random draw, as before).
        A violation that does not end the flight gets only the usual event penalties. cat_seed: seed of that draw."""
        import bluesky_gym
        reward.pop("reach_reward", None)                 # key of older checkpoints; the waypoint reward is removed
        rw = check_reward({**REWARD_DEFAULTS, **reward})
        self.rw = rw
        kw = dict(reach_reward=0.0, drift_penalty=rw["drift_penalty"],
                  intrusion_penalty=rw["intrusion_penalty"], restricted_area_penalty=rw["restricted_penalty"],
                  sector_exit_penalty=rw["sector_exit_penalty"])
        allowed = {"action_frequency", "d_heading", "d_speed"}
        if env_kw and set(env_kw) - allowed:
            raise ValueError(f"env_kw: only {sorted(allowed)} may change, got {sorted(env_kw)}")
        kw.update(env_kw or {})
        self.v2 = v2_kwargs(v2 or {})
        if self.v2["skip_start_events"] and setting != "single":
            raise ValueError("skip_start_events: single agent only (the multi-agent environment has no start tracker)")
        if cat_penalty > 0.0:
            raise ValueError("cat_penalty must be <= 0 (the reward has only negative terms)")
        if cat_penalty < 0.0 and setting != "single":
            raise ValueError("cat_penalty: single agent only")
        self.cat_penalty = float(cat_penalty)
        self.cat_prob = 1.0
        self._cat_rng = np.random.default_rng(cat_seed)
        self.zone_margin_km = float(zone_margin_km)
        self.setting = setting
        if setting == "single":
            import gymnasium as gym
            bluesky_gym.register_envs()
            self.env = gym.make("CompetitionEnv-v0", render_mode=render_mode, **kw)
            self.ids = ["own"]
            self._start_metrics = track_start_intrusions(self.env.unwrapped)
        elif setting == "multi":
            from bluesky_zoo.competition_v0 import CompetitionZooEnv
            self.env = CompetitionZooEnv(n_agents=n_agents, render_mode=render_mode, **kw)
            if fast_metrics:                           # training only (2026-11-20), see rl_tf/fast_metrics.py
                from .fast_metrics import install
                install(self.env)
            self.ids = list(self.env.possible_agents)
        else:
            raise ValueError("setting must be single or multi")
        self.agents = []
        self._prev = {}
        self.last_exec = None                          # heading mask: executed policy actions of the last step
        self._mask_stats = {}
        self._route_stats = {}                         # route around the areas: decisions with a route point
        self.extra_info = False                        # evaluation (2026-11-21): start geometry in the infos
        self._start_info = {}

    def reset(self, seed=None):
        if self.setting == "single":
            o, info0 = self.env.reset(seed=seed)
            obs = {"own": o}
            # violation counts at the reset sample (start inside an area is not avoidable)
            self._cat_prev = dict(intr=0.0, zone=float(info0["restricted_area_events"]),
                                  exit=float(info0["sector_exit_events"]))
        else:
            obs, _ = self.env.reset(seed=seed)
        self.agents = list(obs)
        self._prev = {a: dict(t=0.0, zone=0.0, exit=0.0, turn=0.0, intr=0.0) for a in self.agents}
        if self.v2["skip_start_events"]:               # events that exist at the reset sample get no event penalty
            self._prev["own"].update(zone=self._cat_prev["zone"], exit=self._cat_prev["exit"])
        self._geom = {}
        self._goal_fix = {}                            # per flight: areas left out and approach point (mask_area_goal)
        self._gaps = None                              # narrow passages of this scenario (mask_route_gap_km)
        self._claims, self._yield = {}, {}             # one-way rule (mask_route_oneway_km)
        self._ow_req, self._ow_fail = {}, set()        # one-way rule, role change (mask_oneway_swap)
        self._wm_last, self._wm_prev, self._wm_qdr, self._wm_tgt, self._wm_dec = {}, {}, {}, {}, set()   # mask_wm
        self._add_geometry(obs)
        self.last_exec = None
        if self.extra_info:                            # start geometry: distance to the nearest real area (0 = inside)
            self._start_info = {}                      # and to the nearest other aircraft (not scored)
            for a in obs:
                zones = self._geom[a]["zones"] if self.zone_margin_km <= 0.0 else self._true_zones(a)
                d = zone_distance(zones)
                ac = np.asarray(self._geom[a]["aircraft"], dtype=np.float64).reshape(-1, 2)
                sep = float(np.hypot(ac[:, 0], ac[:, 1]).min()) / NM2KM if len(ac) else 999.0
                self._start_info[a] = {"start_area_km": float(min(d, 999.0)), "start_min_sep_nm": float(min(sep, 999.0))}
        if self.v2["heading_mask"]:                    # per flight: decisions, projected, sum of |angle|, fallbacks
            self._mask_stats = {a: dict(dec=0, proj=0, angle=0.0, fb=0) for a in self.ids}
        self._route_stats = {a: dict(dec=0, via=0, off=0, hist=[]) for a in self.ids}
        self._cmd_stats = {a: dict(hdg_text_fixed=0, act_nonfinite=0) for a in self.ids}   # see env_action
        self._intent = {}                              # commanded headings of this flight (mask_intent)
        self._hold = {}                                # committed headings of this flight (mask_hold)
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
        shadow = mask and bool(self.v2.get("mask_shadow", 0))    # shadow shield (2026-11-25): computes, does not act
        self._free_prev = dict(getattr(self, "_free", {}))   # shares of the last decision (mask_trap_prio)
        self._free = {}                                # free-heading share of this decision (mask_free_n)
        self._trap_step = getattr(self, "_trap_step", 0) + 1
        if mask:
            self.last_exec = {}
            self._proj_cost, self._fb_cost = {}, {}
            self._fb2_spd = {}
        zero = os.environ.get("BLUESKY_TF_ZERO_POLICY", "0") == "1"   # ablation (2026-11-22): policy action 0
        if self.v2.get("mask_wm"):                     # learned predictor: headings at the previous decision
            self._wm_prev = dict(getattr(self, "_wm_last", {}))
            self._wm_last = {str(c): float(h) for c, h in zip(bs.traf.id, bs.traf.hdg)}
            self._wm_dec = set()
        order = list(actions)
        if mask and self.v2.get("mask_order", 0) and len(order) > 1:   # more constrained aircraft decide later
            order.sort(key=lambda k: -self._static_free_count(k))
        for a in order:
            act = actions[a]
            act = np.asarray(act, dtype=np.float64).copy()
            if zero:
                act[:] = 0.0
            if not np.isfinite(act).all():             # BlueSky reads the text "nan" as an airport name: no change
                act[:] = 0.0
                self._cmd_stats[a]["act_nonfinite"] += 1
            idx = bs.traf.id2idx(self._ac_id(a))
            if mask:
                ex = np.clip(act, -1.0, 1.0)
            if idx >= 0:
                goal = (inner.goal_lat, inner.goal_lon) if self.setting == "single" else inner._goal[a]
                if self.v2.get("mask_area_goal", 0):   # approach point of a goal inside or near an area
                    goal = self._goal_fix.get(a, {}).get("eff") or goal
                qdr, dist_nm = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], goal[0], goal[1])
                if self.v2.get("mask_route", 0):        # route around the areas (2026-11-22, rl_tf/route.py)
                    qdr, dist_nm = self._route_ref(a, float(qdr), float(dist_nm), float(bs.traf.hdg[idx]))
                if mask:                               # heading mask (2026-11-21), rl_tf/heading_mask.py
                    ex0 = self._mask_turn(a, float(qdr), float(dist_nm) * NM2KM, float(bs.traf.hdg[idx]), ex[0], idx)
                    if not shadow:                     # shadow: the costs and counts are kept, the policy action flies
                        ex[0] = ex0
                    target = float(qdr) + float(ex[0]) * self.v2["goal_offset_deg"]
                else:
                    target = float(qdr) + float(np.clip(act[0], -1.0, 1.0)) * self.v2["goal_offset_deg"]
                if not hasattr(self, "_intent"):
                    self._intent = {}
                _d = (target - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0   # fix 2026-11-24: the heading
                _dh = float(inner.d_heading)                                   # BlueSky is given (turn clipped)
                self._intent[self._ac_id(a)] = (float(bs.traf.hdg[idx]) + float(np.clip(_d, -_dh, _dh))) % 360.0
                if int(self.v2.get("mask_intent", 0)) >= 2:   # the full commanded heading (the plan of this aircraft)
                    self._intent[self._ac_id(a)] = target % 360.0
                if self.v2.get("mask_wm"):
                    self._wm_tgt[self._ac_id(a)], self._wm_qdr[self._ac_id(a)] = target % 360.0, float(qdr) % 360.0
                    self._wm_dec.add(self._ac_id(a))
                delta = (target - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0
                act[0] = float(np.clip(delta / float(inner.d_heading), -1.0, 1.0))
                spd_pol = float(act[1]) if len(act) > 1 else None
                if len(act) > 1 and float(self.v2.get("mask_speed_floor", -1.0)) > -1.0:   # speed floor (2026-11-24)
                    act[1] = max(float(act[1]), float(self.v2["mask_speed_floor"]))
                if self.v2.get("mask_route_fast", 0.0) and len(act) > 1 and self._route_stats.get(a, {}).get("fast") \
                        and not self._route_stats.get(a, {}).get("off"):
                    act[1] = 1.0                       # long route for the time left: faster
                if self.v2.get("mask_oneway_slow", 0) and len(act) > 1 and self._route_stats.get(a, {}).get("ow_noalt"):
                    act[1] = -1.0                      # one-way rule: yield without another route = arrive later
                if self.v2.get("mask_goal_slow", 0) and len(act) > 1:    # no circling around the goal (2026-11-25)
                    g_real = (inner.goal_lat, inner.goal_lon) if self.setting == "single" else inner._goal[a]
                    q_g, d_g = kwikqdrdist(bs.traf.lat[idx], bs.traf.lon[idx], g_real[0], g_real[1])
                    if float(d_g) * NM2KM < _hm.GOAL_SLOW_KM and \
                            abs((float(q_g) - float(bs.traf.hdg[idx]) + 180.0) % 360.0 - 180.0) > _hm.GOAL_SLOW_DEG:
                        act[1] = -1.0
                if mask and self._fb2_spd.get(a, 0) and len(act) > 1:   # fb2 trap: speed action of this decision
                    act[1] = float(self._fb2_spd[a])
                if shadow and spd_pol is not None:     # shadow: no speed rule of the shield acts
                    act[1] = spd_pol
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
        cool = int(self.v2.get("mask_route_cooldown", 0))
        if st["off"] and cool > 0 and st["dec"] >= st.get("off_until", 0):   # cooldown over (2026-11-23)
            st["off"] = 0
            h.clear()
        plan = None
        reason = None                                  # reason of the route plan (goal rescue)
        prog = dist_nm                                 # progress measure: straight goal distance (NM), as before
        if not st["off"]:
            g = self._geom[a]
            zones = g["zones"] if self.zone_margin_km <= 0.0 else self._true_zones(a)
            zones = self._zones_outside(zones)
            gx, gy = g["goal"]
            margin = float(self.v2["mask_route_km"]) * (1 + st.get("lvl", 0))
            look = float(self.v2.get("mask_route_look_km", 0.0)) or None
            (nx, ny), plen = self._plan_route(zones, g, margin, look, a)
            why = st.setdefault("why", {})
            why[_route.LAST_REASON[0]] = why.get(_route.LAST_REASON[0], 0) + 1
            reason = _route.LAST_REASON[0]
            plan = (nx, ny, gx, gy)
            ff = float(self.v2.get("mask_route_fast", 0.0))
            if ff > 0.0:                               # a long route for the time left: fly faster (2026-11-25)
                import bluesky as bs
                i_ = bs.traf.id2idx(self._ac_id(a))
                gs_ = max(float(bs.traf.gs[i_]), 50.0) if i_ >= 0 else 150.0
                st["fast"] = plen > ff * float(g.get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit) * gs_ / 1000.0
            if self.v2.get("mask_route_progress", 0):  # 2026-11-23: remaining path length (NM); a detour
                prog = plen / NM2KM                    # around areas then counts as progress
        h.append(prog)
        guard = int(self.v2.get("mask_route_guard", 1))
        if guard and not st["off"] and len(h) > ROUTE_WINDOW and h[-1 - ROUTE_WINDOW] - prog < ROUTE_MIN_PROGRESS_NM:
            if guard == 2 and int(st.get("opt", 0)) < max(int(self.v2.get("mask_route_levels", 4)), 4) - 1:   # next route option, new window (2026-11-25)
                st["opt"] = int(st.get("opt", 0)) + 1
                st["n_opt"] = st.get("n_opt", 0) + 1
                h.clear()
                h.append(prog)
            elif self.v2.get("mask_route_escalate", 0) and st.get("lvl", 0) < 2:   # re-plan wider (2026-11-23)
                st["lvl"] = st.get("lvl", 0) + 1
                st["n_esc"] = st.get("n_esc", 0) + 1
                h.clear()
                h.append(prog)                         # fix 2026-11-24: window restarts with the current value
                (nx, ny), plen = self._plan_route(zones, g, float(self.v2["mask_route_km"]) * (1 + st["lvl"]),
                                                  look, a)   # re-plan now (fix)
                plan = (nx, ny, gx, gy)
            else:
                st["off"] = 1
                st["n_off"] = st.get("n_off", 0) + 1
                st["off_until"] = st["dec"] + cool
                st["lvl"] = 0
        K = float(self.v2.get("mask_rescue", 0.0))
        if K > 0.0:                                    # goal rescue (2026-11-29): see rl_tf/heading_mask.py
            fx = self._goal_fix.get(a)
            if fx is not None and not fx.get("cross") and not fx.get("crossed") and \
                    (st["off"] or reason in ("no_path", "near_fail")):
                import bluesky as bs
                i_ = bs.traf.id2idx(self._ac_id(a))
                gs_ = max(float(bs.traf.gs[i_]), 50.0) if i_ >= 0 else 150.0
                left_km = float(self._geom[a].get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit) * gs_ / 1000.0
                if left_km < K * dist_nm * NM2KM:      # the time left is short for the straight distance
                    fx["cross"] = fx["rescue"] = True
        if st["off"]:
            getattr(self, "_claims", {}).pop(a, None)  # no route: no passage claim (one-way rule)
            return qdr, dist_nm
        nx, ny, gx, gy = plan
        if abs(nx - gx) < 1e-9 and abs(ny - gy) < 1e-9:
            return qdr, dist_nm
        st["via"] += 1
        return (hdg + float(np.degrees(np.arctan2(ny, nx)))) % 360.0, float(np.hypot(nx, ny)) / NM2KM

    def _mask_turn(self, a, qdr, goal_km, hdg, turn, idx=None):
        """Heading mask for one aircraft: policy turn action (clipped) -> executed turn action. Static geometry of
        the last observation (areas and sector, own frame). Counts the decision in the flight statistics."""
        v2, g = self.v2, self._geom[a]
        G = float(v2["goal_offset_deg"])
        zones = g["zones"] if self.zone_margin_km <= 0.0 else self._true_zones(a)
        zones_nowait = None
        wk = self._route_stats.get(a, {}).get("ow_wait_k") if v2.get("mask_oneway_wait", 0) else None
        if wk and getattr(self, "_gaps", None):        # one-way rule: wait outside these passages (2026-11-25)
            o_ = np.zeros((1, 2))
            extra = [to_own_frame(self._gaps[k][:, 0], self._gaps[k][:, 1], g["own_lat"], g["own_lon"], g["own_hdg"])
                     for k in wk if k < len(self._gaps)]
            extra = [w for w in extra if not points_in_polygon(o_, w)[0]]
            if extra:
                zones_nowait = zones
                zones = list(zones) + extra
                rs = self._route_stats[a]
                rs["ow_waited"] = rs.get("ow_waited", 0) + 1
        rs_ = self._route_stats.get(a, {})
        ow_turn = False                                # full turn of the one-way rule in progress
        if v2.get("mask_oneway_orbit", 0) and rs_.get("orbit", 0) > 0:   # one-way rule: full turn before a passage
            rs_["orbit"] -= 1
            turn = ((hdg + 60.0 - qdr + 180.0) % 360.0 - 180.0) / float(v2["goal_offset_deg"])
            ow_turn = True
        goal_rel = (qdr - hdg + 180.0) % 360.0 - 180.0
        cur_off = (hdg - qdr + 180.0) % 360.0 - 180.0
        req = float(turn) * G
        if v2.get("mask_sector_back", 0) and g.get("sector") is not None:   # outside the sector: fly to the goal
            s_ = np.asarray(g["sector"], dtype=np.float64).reshape(-1, 2)
            if len(s_) >= 3 and not points_in_polygon(np.zeros((1, 2)), s_)[0]:
                turn, req = 0.0, 0.0
                st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                st0["sec_back"] = st0.get("sec_back", 0) + 1
        if v2.get("mask_mode", "ray") == "arc":        # predicted path with the BlueSky turn model (traffic.py)
            import bluesky as bs
            tas = max(float(bs.traf.tas[idx]), 1.0)
            phi = float(bs.traf.ap.turnphi[idx])
            bank = phi if phi > 1e-12 else float(bs.traf.ap.bankdef[idx])
            rate = float(np.degrees(9.80665 * np.tan(bank) / tas))
            ag = bool(v2.get("mask_area_goal", 0))
            smk = float(v2.get("mask_sector_margin_km", 0.0))
            if ag:                                     # the real goal ends the path check; no shorter block distance
                gr = g.get("goal_real", g["goal"])
                mk_geo = lambda zz: mask_polys(zz, g["sector"], v2["mask_margin_km"], bool(v2["mask_sector"]),
                                               keep_inside=True, cap=(float(gr[0]), float(gr[1]), _hm.CAP_KM),
                                               sector_margin_km=smk)
                goal_km = np.inf
            else:
                mk_geo = lambda zz: mask_polys(zz, g["sector"], v2["mask_margin_km"], bool(v2["mask_sector"]),
                                               sector_margin_km=smk)
            geo = mk_geo(zones)
            intr = None
            if v2.get("mask_intruders", 0):            # other aircraft: absolute velocity = relative + own (own frame)
                gs = float(bs.traf.gs[idx])
                vel = np.asarray(g["aircraft_vel"], dtype=np.float64).reshape(-1, 2) + np.array([gs, 0.0])
                intr = dict(pos=g["aircraft"], vel=vel, sep_km=float(v2["mask_intr_nm"]) * NM2KM,
                            horizon_s=float(v2["mask_intr_horizon_s"]),
                            near_km=float(v2.get("mask_near_nm", 0.0)) * NM2KM,
                            near_floor_km=float(v2.get("mask_near_floor_nm", 0.0)) * NM2KM)
                if v2.get("mask_intent", 0) and self.setting != "single":   # intent sharing (2026-11-24)
                    intr["tracks"] = self._intent_tracks(idx, g, float(v2["mask_intr_horizon_s"]))
                    intr["fb_tracks"] = int(v2.get("mask_intent", 0)) >= 2
                if v2.get("mask_wm") and self.setting != "single":       # learned predictor (2026-11-25)
                    intr["tracks"] = self._wm_tracks(idx, g, float(v2["mask_intr_horizon_s"]))
                    intr["fb_tracks"] = True
            if int(v2.get("mask_free_n", 0)) > 0:      # trap target (2026-11-25): share of free test headings
                from .heading_mask import free_share_arc
                self._free[a] = free_share_arc(geo, goal_rel, G, v2["mask_dist_km"], tas, rate, goal_km, intr,
                                               int(v2["mask_free_n"]))
            off = None
            hold_mode = int(v2.get("mask_hold", 0))
            sep_km = intr["sep_km"] if intr is not None else 0.0
            pref_km = float(v2.get("mask_pref_nm", 0.0)) * NM2KM

            def grid_free():                           # share of the grid headings that are free for the shield
                c_ = np.linspace(-G, G, int(round(2.0 * G / float(v2["mask_step_deg"]))) + 1)
                s_, p_ = offset_check(geo, goal_rel, c_, v2["mask_dist_km"], tas, rate, goal_km, intr)
                return float((s_ & (p_ >= sep_km)).mean())

            p1_set = False                             # the orbit breaker set the request at this decision
            ob_n = int(v2.get("mask_orbit_break", 0))
            if ob_n > 0:                               # limit-orbit breaker (2026-11-26), see rl_tf/heading_mask.py
                ob = self._orbit.setdefault(a, dict(run=0, d0=0.0, hold=0, sticky=False))
                st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                gr_ = g.get("goal_real", g["goal"])
                d_real = float(np.hypot(gr_[0], gr_[1]))
                gf_ = []                               # free-heading share of this decision, computed once if needed

                def ob_free():
                    if not gf_:
                        gf_.append(grid_free())
                    return gf_[0] >= _hm.ORBIT_FREE_SHARE - 1e-9

                clear_km = float(v2.get("mask_orbit_clear_km", 0.0))   # no override with an aircraft this near
                pos_o = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
                near_ok = not (clear_km > 0.0 and len(pos_o) and bool((np.hypot(pos_o[:, 0], pos_o[:, 1]) <= clear_km).any()))
                dl, deadline = float(v2.get("mask_orbit_deadline", 0.0)), False
                if dl > 0.0 and rs_.get("hist"):       # the way left is long for the time left
                    left_s = float(g.get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit)
                    deadline = float(rs_["hist"][-1]) * NM2KM > dl * left_s * max(float(bs.traf.gs[idx]), 50.0) / 1000.0
                if ow_turn:
                    ob["run"] = 0
                elif ob["hold"] > 0:                   # hold: the request is the reference heading
                    ob["hold"] -= 1
                    if near_ok:
                        turn, req, p1_set = 0.0, 0.0, True
                else:
                    if abs(req) >= _hm.ORBIT_LIM_DEG and ob_free():
                        if ob["run"] == 0:
                            ob["d0"] = d_real
                        ob["run"] += 1
                    else:
                        ob["run"] = 0
                    fire = ob["run"] >= ob_n and d_real > ob["d0"] - _hm.ORBIT_FALL_KM
                    if ob["run"] >= ob_n and (fire and near_ok or not fire):
                        ob["run"] = 0                  # a break, or the goal distance fell: the run starts again
                    if not fire and int(v2.get("mask_orbit_guard", 0)) and rs_.get("off") and ob_free():
                        fire = True                    # at the source: the route is off and the headings are free
                    if fire and near_ok:
                        ob["hold"] = max(int(v2.get("mask_orbit_hold", 12)) - 1, 0)
                        ob["sticky"] = True
                        turn, req, p1_set = 0.0, 0.0, True
                        st0["obreak"] = st0.get("obreak", 0) + 1
                        if rs_.get("off"):             # the route comes back: first option, new progress window
                            rs_["off"], rs_["opt"], rs_["lvl"] = 0, 0, 0
                            rs_["hist"].clear()
                            st0["obroute"] = st0.get("obroute", 0) + 1
                    elif ((int(v2.get("mask_orbit_sticky", 0)) and ob["sticky"]) or deadline) and near_ok and ob_free():
                        turn, req, p1_set = 0.0, 0.0, True           # sticky / deadline: the reference heading while the way is free
                        st0["obstick"] = st0.get("obstick", 0) + 1
                if deadline and near_ok:
                    self._fb2_spd[a] = 1               # and the higher speed (a trap fallback sets its own speed)
            jt = float(v2.get("mask_jepa_tie", 0.0))
            rk = getattr(self, "jepa_risk", {}).get(str(self._ac_id(a))) if jt > 0.0 else None
            if rk is not None and not ow_turn and not p1_set:   # JEPA tie-breaker (2026-11-26), see rl_tf/heading_mask.py
                c_ = np.linspace(-G, G, len(rk))
                s_, p_ = offset_check(geo, goal_rel, c_, v2["mask_dist_km"], tas, rate, goal_km, intr)
                sc_ = np.asarray(rk, dtype=np.float64) + float(v2.get("mask_jepa_prog", 0.0)) * (1.0 - np.cos(np.deg2rad(c_)))
                ok_ = s_ & (p_ >= sep_km) & (np.abs(c_) <= _hm.JEPA_TIE_MAX_DEG)
                st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                st0["jdec"] = st0.get("jdec", 0) + 1
                if ok_.any():
                    rq_ = float(np.clip(req, -G, G))
                    s_req = float(np.interp(rq_, c_, sc_))
                    idx_ = np.flatnonzero(ok_)
                    k_ = int(idx_[np.lexsort((np.abs(c_[idx_] - rq_), sc_[idx_]))[0]])   # lowest score, then nearest
                    st0["jgap"] = st0.get("jgap", 0.0) + max(s_req - float(sc_[k_]), 0.0)
                    if s_req - float(sc_[k_]) > jt and abs(float(c_[k_]) - rq_) > 1e-9:
                        req = float(c_[k_])
                        turn = req / G
                        st0["jtie"] = st0.get("jtie", 0) + 1
            cy = float(v2.get("mask_cluster_yield", 0.0))
            if cy > 0.0 and intr is not None and self.setting != "single":   # early yield in a cluster (2026-11-26)
                pos_c = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
                oth_c = [k for k in range(bs.traf.ntraf) if k != idx]
                near_c = [k for m_, k in enumerate(oth_c) if m_ < len(pos_c)
                          and float(np.hypot(pos_c[m_, 0], pos_c[m_, 1])) <= _hm.CLUSTER_KM]
                if len(near_c) >= _hm.CLUSTER_MIN and any(k < idx for k in near_c) and grid_free() < cy:
                    self._fb2_spd[a] = -1
                    st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                    st0["cyield"] = st0.get("cyield", 0) + 1
            hs = self._hold.get(a) if hold_mode else None
            if hs is not None:                         # commitment (mask_hold): keep the heading the mask chose
                h_off = (hs["hdg"] - qdr + 180.0) % 360.0 - 180.0
                st_, sp_ = offset_check(geo, goal_rel, [h_off, 0.0], v2["mask_dist_km"], tas, rate, goal_km, intr)
                turning = abs((hs["hdg"] - hdg + 180.0) % 360.0 - 180.0) > _hm.HOLD_TURN_DEG
                hs["n"] += 1
                if (not turning and st_[1] and sp_[1] >= max(pref_km, sep_km)) or hs["n"] > _hm.HOLD_MAX:
                    self._hold.pop(a)                  # clear of conflict, or held too long: back to the policy
                elif st_[0] and sp_[0] >= sep_km:
                    off, proj, fb = float(h_off), True, False
                    st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                    st0["hold"] = st0.get("hold", 0) + 1
                else:
                    self._hold.pop(a)                  # the committed heading is not free any more: choose again
            if off is None:
                off, proj, fb = choose_offset_arc(geo, goal_rel, req, cur_off, G, v2["mask_dist_km"],
                                                  v2["mask_step_deg"], tas, rate, goal_km, intr,
                                                  float(v2.get("mask_starboard", 0.0)), pref_km,
                                                  int(v2.get("mask_pref_req", 0)),
                                                  float(v2.get("mask_deadend_km", 0.0)))
                if fb and zones_nowait is not None and int(v2.get("mask_oneway_wait", 0)) < 0:
                    geo = mk_geo(zones_nowait)         # trap with the closed passage: open it for this decision
                    off, proj, fb = choose_offset_arc(geo, goal_rel, req, cur_off, G, v2["mask_dist_km"],
                                                      v2["mask_step_deg"], tas, rate, goal_km, intr,
                                                      float(v2.get("mask_starboard", 0.0)), pref_km,
                                                      int(v2.get("mask_pref_req", 0)),
                                                      float(v2.get("mask_deadend_km", 0.0)))
                if hold_mode and proj and not fb:
                    big = abs((qdr + off - hdg + 180.0) % 360.0 - 180.0) > _hm.HOLD_BIG_DEG
                    rs, rp = offset_check(geo, goal_rel, [req], v2["mask_dist_km"], tas, rate, goal_km, intr)
                    hard = bool(rs[0]) and rp[0] < sep_km      # traffic blocked a statically free request
                    soft = bool(rs[0]) and rp[0] >= sep_km     # free but marginal request (mask_pref_req)
                    if hold_mode >= 3 or big or hard or (hold_mode >= 2 and soft):
                        self._hold[a] = dict(hdg=(qdr + off) % 360.0, n=0)
            if proj and not fb and intr is not None and v2.get("mask_speed", 0):   # speed before turning (2026-11-23)
                spd = speed_option(geo, goal_rel, req, tas, rate, v2["mask_dist_km"], goal_km, intr,
                                   float(v2["mask_fb2_dv_ms"]))
                if spd:
                    off, proj = req, False
                    self._fb2_spd[a] = spd
                    st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                    st0["spd"] = st0.get("spd", 0) + 1
            if intr is not None and not fb and (v2.get("mask_critic") or v2.get("mask_explore", 0.0)
                                                 or v2.get("mask_critic_log", 0)):
                self._critic_step(a, geo, goal_rel, req, G, v2, goal_km, tas, rate, intr, proj, off)
                off, proj = self._crit_off.get(a, (off, proj)) if proj else (off, proj)
            tight = int(v2.get("mask_tight", 0))
            t_off = None
            if fb and tight == 1:                      # trap: headings that keep a free turning circle (2026-11-25)
                t_off = choose_tight(geo, goal_rel, req, cur_off, G, v2["mask_step_deg"], tas, rate, intr, pref_km)
            rules = int(v2.get("mask_trap_rules", 0)) if (fb and intr is not None and self.setting != "single") else 0
            keep, gives_way = False, False
            if rules & 5:                              # shared trap (2026-11-25): another aircraft in trap fallback near
                last = getattr(self, "_trap_last", {})
                pos_ = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
                others_ = [k for k in range(bs.traf.ntraf) if k != idx]
                part = [k for m_, k in enumerate(others_) if m_ < len(pos_)
                        and last.get(str(bs.traf.id[k]), -9) >= self._trap_step - 1
                        and float(np.hypot(pos_[m_, 0], pos_[m_, 1])) <= _hm.TRAP_PAIR_KM]
                st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                ts_ = getattr(self, "trap_score", None) if int(v2.get("mask_trap_prio", 0)) else None
                ids_ = [str(bs.traf.id[k]) for k in [idx] + part]
                if ts_ is not None and all(i_ in ts_ for i_ in ids_):   # learned priority: lower predicted free share
                    fp_ = getattr(self, "_free_prev", {})
                    sc_ = {k: (fp_.get(str(bs.traf.id[k]), 0.0) + ts_[str(bs.traf.id[k])], k) for k in [idx] + part}
                    first = all(sc_[idx] < sc_[k] for k in part)
                    if first != all(idx < k for k in part):
                        st0["tflip"] = st0.get("tflip", 0) + 1
                else:
                    first = all(idx < k for k in part)
                if part and first:                          # priority: keep the heading if it is statically free
                    dk_ = min(float(v2["mask_dist_km"]), float(goal_km))
                    pm_ = [m_ for m_, k in enumerate(others_) if k in part]     # the other aircraft must stay clear
                    io_ = dict(intr, pos=np.delete(pos_, pm_, axis=0),
                               vel=np.delete(np.asarray(intr["vel"], dtype=np.float64).reshape(-1, 2), pm_, axis=0))
                    if intr.get("tracks") is not None:
                        io_["tracks"] = np.delete(np.asarray(intr["tracks"], dtype=np.float64), pm_, axis=0)
                    sep_o = float(_hm.separation_all(np.array([goal_rel + cur_off]), tas, rate, io_)[0]) \
                        if len(io_["pos"]) else np.inf
                    if (rules & 1) and sep_o >= sep_km and \
                            _hm.free_path(geo if geo is not None else ([], None), np.array([goal_rel + cur_off]),
                                          tas, rate, dk_)[0] >= dk_:
                        keep = True
                        off, proj = float(cur_off), True
                        self._fb2_spd[a] = 0
                        st0["tkeep"] = st0.get("tkeep", 0) + 1
                elif part:
                    gives_way = True
                    st0["tyield"] = st0.get("tyield", 0) + 1
            if keep:
                pass
            elif fb and t_off is None and v2.get("mask_fb2", 0) and rules:   # trap rules of 2026-11-25
                from .heading_mask import choose_trap_fb3
                off, spd, lvl = choose_trap_fb3(geo, goal_rel, req, cur_off, v2["mask_dist_km"], v2["mask_step_deg"],
                                                tas, rate, goal_km, intr, float(v2["mask_fb2_dv_ms"]),
                                                los_first=bool(rules & 2), yield_slow=bool(rules & 4) and gives_way,
                                                los_km=float(v2.get("mask_trap_los_nm", 5.0)) * NM2KM,
                                                no_exit=int(v2.get("mask_trap_noexit", 0)))
                self._fb2_spd[a] = spd
                if lvl >= 1.0 and tight == 2:          # no free and separated heading: the weaker static test first
                    t_off = choose_tight(geo, goal_rel, req, cur_off, G, v2["mask_step_deg"], tas, rate, intr,
                                         pref_km, full=True)
                    if t_off is not None:
                        self._fb2_spd[a] = 0
                th_nm = float(v2.get("mask_trap_hold", 0.0))
                if t_off is None and lvl == 1.0 and th_nm > 0.0:   # hold before enter (2026-11-26)
                    t_off = _hm.choose_trap_hold(geo, goal_rel, cur_off, v2["mask_step_deg"], tas, rate, intr,
                                                 th_nm * NM2KM)
                    if t_off is not None:
                        self._fb2_spd[a] = 0
                        st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                        st0["thold"] = st0.get("thold", 0) + 1
                if t_off is None and lvl == 1.0:
                    st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                    st0["tarea"] = st0.get("tarea", 0) + 1
            elif fb and t_off is None and v2.get("mask_fb2", 0):   # trap: full circle and speed (2026-11-23)
                off, spd = choose_trap_fb2(geo, goal_rel, req, cur_off, v2["mask_dist_km"], v2["mask_step_deg"],
                                           tas, rate, goal_km, intr, float(v2["mask_fb2_dv_ms"]))
                if not hasattr(self, "_fb2_spd"):
                    self._fb2_spd = {}
                self._fb2_spd[a] = spd
                if tight == 2 and intr is not None:    # the full circle has no free heading: weaker static test
                    s2, p2 = offset_check(geo, goal_rel, [off], v2["mask_dist_km"], tas, rate, goal_km, intr)
                    if not (s2[0] and p2[0] >= sep_km):
                        t_off = choose_tight(geo, goal_rel, req, cur_off, G, v2["mask_step_deg"], tas, rate, intr,
                                             pref_km, full=True)
                        if t_off is not None:
                            self._fb2_spd[a] = 0
            if t_off is not None:
                off = t_off
                st0 = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                st0["tight"] = st0.get("tight", 0) + 1
        else:
            edges = mask_geometry(zones, g["sector"], v2["mask_margin_km"], bool(v2["mask_sector"]))
            off, proj, fb = choose_offset(edges, goal_rel, req, cur_off, G, v2["mask_dist_km"], v2["mask_step_deg"],
                                          goal_km)
        self._proj_cost[a] = abs(off - req) / G if proj else 0.0     # shield distillation cost of this decision
        self._fb_cost[a] = 1.0 if (proj and fb) else 0.0              # trapped: no free heading
        st = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
        st["dec"] += 1
        if proj:
            st["proj"] += 1
            st["angle"] += abs(off - req)
            st["fb"] += int(fb)
        if proj and fb:                                # mask_trap_rules: this aircraft is in trap fallback now
            self._trap_last = getattr(self, "_trap_last", {})
            self._trap_last[str(self._ac_id(a))] = getattr(self, "_trap_step", 0)
        ts = float(v2.get("mask_trap_share", -1.0))    # trap event (2026-11-25): fallback, or few free headings
        if (proj and fb) or (ts >= 0.0 and getattr(self, "_free", {}).get(a, 1.0) <= ts):
            st["trap"] = st.get("trap", 0) + 1
        return off / G if proj else float(turn)

    def _critic_step(self, a, geo, goal_rel, req, G, v2, goal_km, tas, rate, intr, proj, off0):
        """Learned safety critic (2026-11-24): rank the allowed headings when the request is blocked; log features."""
        from .safety_critic import cand_features, Critic, _wrap
        from .heading_mask import free_path, min_separation, ARC_FALLBACK_FACTOR
        if not hasattr(self, "_crit_rng"):
            self._crit_rng = np.random.default_rng(12345)
            self._critic = Critic(v2["mask_critic"]) if v2.get("mask_critic") else None
        self._crit_off = {}
        off = off0 if proj else req
        if proj:                                       # fix 2026-11-24: skip a free (only marginal) request
            g1 = geo if geo is not None else ([], None)
            dk = min(float(v2["mask_dist_km"]), float(goal_km))
            if (free_path(g1, np.array([goal_rel + req]), tas, rate, dk)[0] >= dk
                    and min_separation(np.array([goal_rel + req]), tas, rate, intr)[0] >= intr["sep_km"]):
                proj = False
        if proj:
            dkm = min(float(v2["mask_dist_km"]), float(goal_km))
            n = int(round(2.0 * G / float(v2["mask_step_deg"])))
            cand = np.linspace(-G, G, n + 1)
            g0 = geo if geo is not None else ([], None)
            ok = free_path(g0, goal_rel + cand, tas, rate, ARC_FALLBACK_FACTOR * dkm) >= dkm
            ok &= min_separation(goal_rel + cand, tas, rate, intr) >= intr["sep_km"]
            idx = np.flatnonzero(ok)
            if len(idx):
                k = None
                if v2.get("mask_explore", 0.0) and self._crit_rng.random() < float(v2["mask_explore"]):
                    k = int(self._crit_rng.choice(idx))
                elif self._critic is not None:
                    Fc = cand_features(geo, goal_rel, cand[idx], req, G, v2["mask_dist_km"], goal_km, tas, rate, intr)
                    r = self._critic.risk(Fc) + self._critic.alpha * np.abs(_wrap(cand[idx] - req)) / 180.0
                    k = int(idx[int(np.argmin(r))])
                if k is not None:
                    off = float(cand[k])
                    self._crit_off[a] = (off, True)
                    st = self._mask_stats.setdefault(a, dict(dec=0, proj=0, angle=0.0, fb=0))
                    st["crit"] = st.get("crit", 0) + 1
        if v2.get("mask_critic_log", 0):
            f = cand_features(geo, goal_rel, [off], req, G, v2["mask_dist_km"], goal_km, tas, rate,
                              intr)[0]
            if not hasattr(self, "_critic_log"):
                self._critic_log = []
            self._critic_log.append((a, getattr(self, "_cur_step", -1), f, float(proj)))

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
        intent = getattr(self, "_intent", {})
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

    def _static_free_count(self, a):
        """Count of statically free candidate headings of aircraft a (mask_order); large = little constrained."""
        import bluesky as bs
        v2, g = self.v2, self._geom.get(a)
        idx = bs.traf.id2idx(self._ac_id(a))
        if g is None or idx < 0:
            return 99
        tas = max(float(bs.traf.tas[idx]), 1.0)
        phi = float(bs.traf.ap.turnphi[idx])
        bank = phi if phi > 1e-12 else float(bs.traf.ap.bankdef[idx])
        rate = float(np.degrees(9.80665 * np.tan(bank) / tas))
        geo = mask_polys(g["zones"], g["sector"], v2["mask_margin_km"], bool(v2["mask_sector"]), keep_inside=True)
        G = float(v2["goal_offset_deg"])
        rel = float(np.degrees(np.arctan2(g["goal"][1], g["goal"][0])))
        cand = np.linspace(-G, G, int(round(2.0 * G / float(v2["mask_step_deg"]))) + 1)
        return int(offset_check(geo, rel, cand, v2["mask_dist_km"], tas, rate)[0].sum())

    def _plan_route(self, zones, g, margin, look, a=None):
        """route_plan for the geometry g of one aircraft, with the route options of 2026-11-25:
        mask_route_gap_km (narrow passages closed), mask_route_budget / mask_route_guard 2 (route options margin,
        margin / 2, margin / 4), mask_route_oneway_km (one-way rule). route.LAST_REASON holds the reason of the plan
        that is returned. See rl_tf/heading_mask.py for each flag."""
        v2 = self.v2
        kw = dict(look_km=look, near_ok=bool(v2.get("mask_route_near", 0)),
                  sector_margin_km=float(v2.get("mask_route_sector_km", 0.0)))
        goal = (g["goal"][0], g["goal"][1])
        zones = list(zones)
        W, OW = float(v2.get("mask_route_gap_km", 0.0)), float(v2.get("mask_route_oneway_km", 0.0))
        oneway = OW > 0.0 and a is not None
        gp, holds = [], []
        if W > 0.0 or oneway:
            if getattr(self, "_gaps", None) is None:
                self._gaps = self._make_gaps(max(W, OW))
            o, gg = np.zeros((1, 2)), np.asarray(goal, dtype=np.float64).reshape(1, 2)
            gp = [to_own_frame(v[:, 0], v[:, 1], g["own_lat"], g["own_lon"], g["own_hdg"]) for v in self._gaps]
            holds = [bool(points_in_polygon(o, w)[0] or points_in_polygon(gg, w)[0]) for w in gp]
        static = [w for w, h in zip(gp, holds) if not h] if W > 0.0 else []
        f = float(v2.get("mask_route_budget", 0.0))
        options = f > 0.0 or int(v2.get("mask_route_guard", 1)) == 2
        st = self._route_stats.setdefault(a, dict(dec=0, via=0, off=0, hist=[]))
        reach, gs = np.inf, 150.0
        if options or oneway:
            import bluesky as bs
            idx = bs.traf.id2idx(self._ac_id(a)) if a is not None else -1
            gs = max(float(bs.traf.gs[idx]), 50.0) if idx >= 0 else 150.0
            if f > 0.0:
                reach = f * float(g.get("time_left", 1.0)) * float(self.env.unwrapped.episode_time_limit) * gs / 1000.0
        n_lv = max(int(v2.get("mask_route_levels", 4)), 4)       # route options: 4 = margin, / 2, / 4 (as before)
        fit = reach                                    # a plan fits if it is not longer than this
        hy = float(v2.get("mask_route_hyst", 0.0))
        if hy > 0.0 and options and st.get("plen_last") is not None and not st.get("off"):
            fit = min(reach, hy * float(st["plen_last"]) + _hm.ROUTE_HYST_KM)   # and not much longer than the last plan

        def plan(more, commit):
            """((point, length), reason, path) for the areas plus the obstacles `more`."""
            if options:                                # 0: passages closed, 1: margin, 2: margin / 2, 3: margin / 4
                levels = [(zones + static + more, margin) if static else None, (zones + more, margin),
                          (zones + more, 0.5 * margin), (zones + more, 0.25 * margin)]
                levels += [(zones + more, margin / 2.0 ** j) for j in range(3, n_lv - 1)]   # mask_route_levels > 4
                best, rejected, k0 = None, False, int(st.get("opt", 0))
                for k in range(k0, len(levels)):
                    if levels[k] is None:
                        continue
                    out = route_plan(levels[k][0], goal, levels[k][1], g["sector"], **kw)
                    why = _route.LAST_REASON[0]
                    if why in ("path", "direct"):
                        if out[1] <= fit:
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
            elif static:
                out = route_plan(zones + static + more, goal, margin, g["sector"], **kw)
                if _route.LAST_REASON[0] not in ("no_path", "near_fail"):
                    return out, _route.LAST_REASON[0], _route.LAST_PATH[0]
            out = route_plan(zones + more, goal, margin, g["sector"], **kw)
            return out, _route.LAST_REASON[0], _route.LAST_PATH[0]

        out, why, path = plan([], True)
        if oneway:
            single = self.setting == "single"         # SA: the own aircraft yields to every scripted aircraft
            now = 0.0 if single else float(self.env.unwrapped.sim_time)
            cl = self._passage_claims(path, gp, g, now, gs)
            avoid = [k for k in (self._yield_scripted(cl, gp, g) if single else self._must_yield(a, cl)) if not holds[k]]
            if single:                                 # keep a closed passage closed for 12 decisions (no alternation)
                mem = st.setdefault("ow_mem", {})
                for k in avoid:
                    mem[k] = int(st.get("dec", 0)) + 12
                avoid = [k for k, until in mem.items() if until > int(st.get("dec", 0)) and k < len(holds) and not holds[k]]
            elif int(v2.get("mask_oneway_hold", 0)) > 0:   # memory and a limit of detours per flight (2026-11-25)
                mem, dec_now = st.setdefault("ow_mem", {}), int(st.get("dec", 0))
                for k in avoid:
                    if mem.get(k, -1) > dec_now:
                        continue                       # already closed for this aircraft
                    if st.get("ow_n", 0) < _hm.ONEWAY_MAX_YIELDS:
                        mem[k] = dec_now + int(v2["mask_oneway_hold"])
                        st["ow_n"] = st.get("ow_n", 0) + 1
                avoid = [k for k, until in mem.items() if until > dec_now and k < len(holds) and not holds[k]]
            st["ow_wait_k"], st["ow_noalt"] = [], False
            swap = (not single) and bool(v2.get("mask_oneway_swap", 0))
            if swap:                                   # the requests of this aircraft are made again below if needed
                for key in [x for x, v_ in self._ow_req.items() if v_ == a]:
                    del self._ow_req[key]
            if avoid:
                out2, why2, path2 = plan([gp[k] for k in avoid], False)
                if why2 in ("path", "direct") and out2[1] <= min(reach, 2.0 * out[1] + 50.0):
                    out, why, path = out2, why2, path2
                    cl = self._passage_claims(path, gp, g, now, gs)
                    st["n_yield"] = st.get("n_yield", 0) + 1
                else:
                    if swap:
                        for (k, b) in list(self._yield.get(a, ())):
                            if k not in avoid:
                                continue
                            if self._ow_req.get((k, a)) == b:     # a was asked, but has no other route either
                                self._ow_fail.add((k, a))
                                self._yield[a].discard((k, b))
                            else:
                                self._ow_req[(k, b)] = a          # ask the aircraft with priority to take another route
                    st["ow_noalt"] = any(k in cl and not cl[k][3] for k in avoid)      # must yield, no other route
                    if (not single) and st["ow_noalt"] and st.get("orbit", 0) <= 0 and \
                            st.get("orbit_n", 0) < int(v2.get("mask_oneway_orbit", 0)):
                        eta = min(cl[k][0] - now for k in avoid if k in cl and not cl[k][3])
                        if 80.0 <= eta <= 500.0:       # one full turn before the passage (2026-11-25)
                            st["orbit"], st["orbit_n"] = _hm.ORBIT_STEPS, st.get("orbit_n", 0) + 1
                    if st.get("ow_waited", 0) < abs(int(v2.get("mask_oneway_wait", 0))):
                        st["ow_wait_k"] = [k for k in avoid if k in cl and not cl[k][3]]   # wait outside
            if not single:
                self._claims[a] = cl
        _route.LAST_REASON[0] = why
        if why in ("path", "direct"):
            st["plen_last"] = float(out[1])            # length of the plan in use (mask_route_hyst)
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

    def _yield_scripted(self, cl, gp, g):
        """One-way rule, single agent: the passages on the own path that a scripted aircraft (straight line, constant
        speed) uses in the opposite direction at the same time. The own aircraft always yields."""
        if not cl:
            return []
        pos = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(g["aircraft_vel"], dtype=np.float64).reshape(-1, 2).copy()
        import bluesky as bs
        idx = bs.traf.id2idx(self._ac_id("own"))
        vel[:, 0] += float(bs.traf.gs[idx]) if idx >= 0 else 0.0        # relative -> absolute velocity (own frame)
        out = []
        for m in range(len(pos)):
            v = float(np.hypot(vel[m, 0], vel[m, 1]))
            if v < 1.0:
                continue
            clb = self._passage_claims(np.stack([pos[m], pos[m] + vel[m] / v * 250.0]), gp, g, 0.0, v)
            for k, (tin, tout, ang, inside) in cl.items():
                if k not in clb:
                    continue
                tin_b, tout_b, ang_b, _ = clb[k]
                if abs((ang - ang_b + 180.0) % 360.0 - 180.0) < 100.0:
                    continue
                if tin > tout_b + _hm.ONEWAY_BUFFER_S or tin_b > tout + _hm.ONEWAY_BUFFER_S:
                    continue
                out.append(k)
        return sorted(set(out))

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
                if self.v2.get("mask_oneway_swap", 0) and self._ow_req.get((k, a)) == b and not inside \
                        and (k, a) not in self._ow_fail:
                    y = True                           # b has no other route and asks a to take one
                elif (k, a) in self._yield.get(b, ()):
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

    def _wm_tracks(self, idx, g, horizon_s):
        """Predicted tracks [M, P, 2] (own frame of aircraft idx, km, at t = ARC_DT_S * (1..P)) of the other aircraft from
        the learned predictor (mask_wm, rl_tf/wm_pred.py). Same order as g["aircraft"]."""
        import bluesky as bs
        from .wm_pred import features, Predictor
        if getattr(self, "_wm", None) is None:
            self._wm = Predictor(self.v2["mask_wm"])
        P = int(np.ceil(horizon_s / _hm.ARC_DT_S))
        t = _hm.ARC_DT_S * np.arange(1, P + 1)
        n = bs.traf.ntraf
        ids = [str(c) for c in bs.traf.id]
        lat0, lon0, h0 = float(bs.traf.lat[idx]), float(bs.traf.lon[idx]), np.deg2rad(float(bs.traf.hdg[idx]))
        ne = to_own_frame(bs.traf.lat, bs.traf.lon, lat0, lon0, 0.0).reshape(-1, 2)      # (north, east) km
        xy = np.stack([ne[:, 1], ne[:, 0]], axis=1)
        hdg, gs = np.asarray(bs.traf.hdg, dtype=np.float64), np.asarray(bs.traf.gs, dtype=np.float64)
        prev = np.array([self._wm_prev.get(c, np.nan) for c in ids])
        tgt = np.array([self._wm_tgt.get(c, np.nan) for c in ids])
        qdr = np.array([self._wm_qdr.get(c, np.nan) for c in ids])
        dec = np.array([1.0 if c in self._wm_dec else 0.0 for c in ids])
        gl = np.array([self.env.unwrapped._goal[c] for c in ids], dtype=np.float64)
        gne = to_own_frame(gl[:, 0], gl[:, 1], lat0, lon0, 0.0).reshape(-1, 2)
        goals = np.stack([gne[:, 1], gne[:, 0]], axis=1)
        others = [k for k in range(n) if k != idx]
        pos = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        out = np.zeros((len(others), P, 2))
        if not others:
            return out
        alive = np.ones(n, dtype=bool)
        Z = np.stack([features(xy, hdg, gs, alive, prev, tgt, qdr, dec, goals, k, idx) for k in others])
        D = self._wm.displacement(Z, gs[others])       # [M, H, 2] forward / right of each aircraft, km
        H = D.shape[1]
        tk = 10.0 * np.arange(0, H + 1)
        for m, k in enumerate(others):
            hk = np.deg2rad(hdg[k])
            east = D[m, :, 0] * np.sin(hk) + D[m, :, 1] * np.cos(hk)
            north = D[m, :, 0] * np.cos(hk) - D[m, :, 1] * np.sin(hk)
            xk = np.concatenate([[0.0], east * np.sin(h0) + north * np.cos(h0)])       # own frame: x nose, y starboard
            yk = np.concatenate([[0.0], east * np.cos(h0) - north * np.sin(h0)])
            x, y = np.interp(t, tk, xk), np.interp(t, tk, yk)
            late = t > tk[-1]                          # beyond the predictor: straight line with its last step
            if late.any():
                x[late] = xk[-1] + (xk[-1] - xk[-2]) * (t[late] - tk[-1]) / 10.0
                y[late] = yk[-1] + (yk[-1] - yk[-2]) * (t[late] - tk[-1]) / 10.0
            out[m, :, 0], out[m, :, 1] = pos[m, 0] + x, pos[m, 1] + y
            gk = np.array([goals[k, 0] * np.sin(h0) + goals[k, 1] * np.cos(h0), goals[k, 0] * np.cos(h0) - goals[k, 1] * np.sin(h0)])
            hit = np.hypot(out[m, :, 0] - gk[0], out[m, :, 1] - gk[1]) < _hm.CAP_KM
            if hit.any():                              # the aircraft is deleted when it reaches its goal
                out[m, int(hit.argmax()):, :] = 1.0e6
        return out

    def _true_zones(self, a):
        """The real restricted areas in the own frame (the observation may show them grown by zone_margin_km)."""
        import bluesky as bs
        idx = bs.traf.id2idx(self._ac_id(a))
        lat0, lon0, hdg = float(bs.traf.lat[idx]), float(bs.traf.lon[idx]), float(bs.traf.hdg[idx])
        return [to_own_frame(np.asarray(z.vertices)[:, 0], np.asarray(z.vertices)[:, 1], lat0, lon0, hdg)
                for z in self.env.unwrapped.scenario.obstacles]

    def step(self, actions):
        env_acts = self.env_action(actions)
        if self.setting == "single":
            o, r, te, tr, info = self.env.step(np.asarray(env_acts["own"], dtype=np.float64))
            info = {**info, **self._start_metrics}     # official metrics unchanged; START_KEYS added
            obs, rew, term, trunc, infos = {"own": o}, {"own": r}, {"own": te}, {"own": tr}, {"own": info}
            self.agents = [] if (te or tr) else ["own"]
        else:
            obs, rew, term, trunc, infos = self.env.step(env_acts)
            self.agents = list(self.env.agents)
        self._add_geometry(obs)
        self._route_obs(obs)
        v2 = self.v2
        if self.cat_penalty < 0.0:                     # constraints as terminations (training only)
            i, cp = infos["own"], self._cat_prev
            now = dict(intr=float(i["intrusion_events_no_start"]), zone=float(i["restricted_area_events"]),
                       exit=float(i["sector_exit_events"]))
            hit = any(now[k] > cp[k] for k in now)
            self._cat_prev = now
            if hit and self.cat_prob < 1.0:            # random CaT: no draw at cat_prob 1.0 (behaviour as before)
                hit = bool(self._cat_rng.random() < self.cat_prob)
            if hit and not (term["own"] or trunc["own"]):
                term = {"own": True}
                self.agents = []
            infos["own"] = {**i, "cat_end": 1.0 if hit else 0.0}
        rw, out_rew = self.rw, {}
        for a in obs:
            i, p = infos[a], self._prev[a]
            t, zone, ext = float(i["flight_time"]), float(i["restricted_area_events"]), float(i["sector_exit_events"])
            ex = self.last_exec                       # heading mask on: the executed turn action
            turn = float(ex[a][0]) if ex and a in ex else float(actions[a][0])
            intr = float(i["intrusion_events_no_start"] if v2["skip_start_events"] else i["intrusion_events"])
            # reward_goal (2026-11-24, documented): "obs" (default) = the goal of the observation, i.e. the route point
            # while --mask-route-obs is on (the heading penalty then rewards following the route; all route models
            # were trained so); "real" = always the real goal.
            if v2.get("reward_goal", "obs") == "real":
                gx, gy = self._geom[a]["goal"]
            else:
                gx, gy = obs[a][GEOM_KEY]["goal"]                      # own frame: origin = own aircraft, x = nose
            goal_km = float(np.hypot(gx, gy))
            cos_psi = float(gx) / goal_km if goal_km > 1e-9 else 1.0
            out_rew[a] = (float(rew[a]) + rw["time_penalty"] * (t - p["t"])
                          + rw["goal_distance_penalty"] * goal_km * (t - p["t"])
                          + rw["heading_penalty"] * (1.0 - cos_psi) * (t - p["t"])
                          + rw["zone_entry_penalty"] * (zone - p["zone"])
                          + rw["sector_exit_event_penalty"] * (ext - p["exit"])
                          + rw["intrusion_event_penalty"] * (intr - p["intr"])
                          + rw["turn_change_penalty"] * abs(turn - p["turn"]))
            if v2.get("mask_route_off_penalty", 0.0) < 0.0:   # no progress while the route is off (2026-11-25)
                gr = self._geom[a].get("goal_real", self._geom[a]["goal"])
                d_now = float(np.hypot(gr[0], gr[1]))
                if self._route_stats.get(a, {}).get("off") and "gd" in p and t > p["t"]:
                    prog = min(max((p["gd"] - d_now) / (ROUTE_OFF_SPEED_KMS * (t - p["t"])), 0.0), 1.0)
                    out_rew[a] += v2["mask_route_off_penalty"] * (t - p["t"]) * (1.0 - prog)
                p["gd"] = d_now
            if v2["cpa_margin_penalty"] < 0.0:
                out_rew[a] += v2["cpa_margin_penalty"] * (t - p["t"]) * cpa_margin_cost(
                    obs[a][GEOM_KEY], v2["cpa_margin_nm"] * NM2KM, v2["cpa_horizon_s"])
            if v2["zone_margin_penalty"] < 0.0:
                out_rew[a] += v2["zone_margin_penalty"] * (t - p["t"]) * zone_margin_cost(
                    obs[a][GEOM_KEY], v2["zone_buffer_km"])
            if self.cat_penalty < 0.0 and infos[a].get("cat_end"):
                out_rew[a] += self.cat_penalty
            if v2["timeout_penalty"] < 0.0 and trunc[a] and not term[a] and float(i["waypoint_reached"]) < 1.0:
                out_rew[a] += v2["timeout_penalty"]
            if v2.get("mask_proj_penalty", 0.0) < 0.0:     # shield distillation (2026-11-22)
                out_rew[a] += v2["mask_proj_penalty"] * getattr(self, "_proj_cost", {}).get(a, 0.0)
            if v2.get("mask_fallback_penalty", 0.0) < 0.0:  # trap penalty (2026-11-22)
                out_rew[a] += v2["mask_fallback_penalty"] * getattr(self, "_fb_cost", {}).get(a, 0.0)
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
                            "mask_speed_changes": float(st.get("spd", 0)), "trap_events": float(st.get("trap", 0)),
                            "trap_keep": float(st.get("tkeep", 0)), "trap_yield": float(st.get("tyield", 0)),
                            "trap_area": float(st.get("tarea", 0)), "trap_flip": float(st.get("tflip", 0))}
                if v2.get("mask_orbit_break", 0) or v2.get("mask_cluster_yield", 0.0) or v2.get("mask_trap_hold", 0.0):
                    infos[a].update(orbit_breaks=float(st.get("obreak", 0)), orbit_route_on=float(st.get("obroute", 0)),
                                    orbit_sticky=float(st.get("obstick", 0)),
                                    cluster_yields=float(st.get("cyield", 0)), trap_holds=float(st.get("thold", 0)))
                if v2.get("mask_sector_back", 0):
                    infos[a]["sector_back"] = float(st.get("sec_back", 0))
                if int(v2.get("mask_area_goal", 0)) >= 2 or v2.get("mask_rescue", 0.0):   # crossings (not scored)
                    fx_ = self._goal_fix.get(a, {})
                    infos[a].update(area_cross=float(bool(fx_.get("crossed"))),
                                    goal_rescue=float(bool(fx_.get("crossed") and fx_.get("rescue"))))
        if self.v2["heading_mask"] and self.v2.get("mask_jepa_tie", 0.0):   # JEPA tie-breaker counts (not scored)
            for a in obs:
                st = self._mask_stats.get(a, {})
                infos[a].update(jepa_decisions=float(st.get("jdec", 0)), jepa_ties=float(st.get("jtie", 0)),
                                jepa_gap_sum=float(st.get("jgap", 0.0)))
        if self.v2.get("mask_route", 0):              # route statistics of the flight so far (not scored)
            for a in obs:
                rs = self._route_stats.get(a, {})
                infos[a] = {**infos[a], "route_via": float(rs.get("via", 0)),
                            "route_off": float(rs.get("off", 0) or rs.get("n_off", 0) > 0),
                            "route_n_off": float(rs.get("n_off", 0)), "route_n_esc": float(rs.get("n_esc", 0)),
                            **{f"route_why_{k}": float(v) for k, v in rs.get("why", {}).items()}}
        return obs, out_rew, {a: bool(term[a]) for a in obs}, {a: bool(trunc[a]) for a in obs}, infos

    def set_cat_prob(self, p):
        """Random CaT (2026-11-19): probability in (0, 1] that a violation ends the flight, from the next step on."""
        if not 0.0 < float(p) <= 1.0:
            raise ValueError("cat_prob must be in (0, 1]")
        self.cat_prob = float(p)

    def set_density(self, n_intruders, n_obstacles):
        """Curriculum (2026-11-13): the scenario generator makes n_intruders other aircraft and n_obstacles restricted
        areas from the next reset on. The generator reads both counts at each reset (core/scenario.py). The size of
        the observation of the environment does not change: absent objects are empty rows. The competition values
        are 10 and 5 (the constructor defaults)."""
        gen = getattr(self.env.unwrapped, "scenario_generator", None)
        if gen is None:
            raise ValueError("this environment has no scenario_generator; curriculum is not possible")
        gen.n_intruders, gen.n_obstacles = int(n_intruders), int(n_obstacles)

    def _ac_id(self, a):
        return self.env.unwrapped.agent if self.setting == "single" else a

    def _add_geometry(self, obs):
        """Add the exact simulator geometry for the lidar (own frame, km) to each observation (key GEOM_KEY).
        An aircraft that BlueSky has deleted (waypoint reached) keeps its last geometry."""
        import bluesky as bs
        inner = self.env.unwrapped
        sc = inner.scenario
        for a, o in obs.items():
            idx = bs.traf.id2idx(self._ac_id(a))
            if idx < 0:
                o[GEOM_KEY] = self._geom[a]
                continue
            lat0, lon0, hdg = float(bs.traf.lat[idx]), float(bs.traf.lon[idx]), float(bs.traf.hdg[idx])
            frame = lambda ll: to_own_frame(np.asarray(ll)[:, 0], np.asarray(ll)[:, 1], lat0, lon0, hdg)
            others = np.arange(bs.traf.ntraf) != idx
            h = np.deg2rad(hdg)                        # velocity of the others minus the own velocity, own frame, m/s
            ve, vn = bs.traf.gseast[others] - bs.traf.gseast[idx], bs.traf.gsnorth[others] - bs.traf.gsnorth[idx]
            vel = np.stack([ve * np.sin(h) + vn * np.cos(h), ve * np.cos(h) - vn * np.sin(h)], axis=-1).reshape(-1, 2)
            goal = (inner.goal_lat, inner.goal_lon) if self.setting == "single" else inner._goal[a]
            t_now = float(inner.metrics[inner.agent]["flight_time"]) if self.setting == "single" else float(inner.sim_time)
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
                                rs["off"], rs["opt"], rs["lvl"] = 0, 0, 0
                                rs["hist"].clear()
                zones = [z for i, z in enumerate(zones) if i not in fx["exempt"]]
                goal = fx["eff"] or goal
            if self.zone_margin_km > 0.0:
                zones = [inflate_polygon(z, self.zone_margin_km) for z in zones]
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
            zones = g["zones"] if self.zone_margin_km <= 0.0 else self._true_zones(a)
            zones = self._zones_outside(zones)
            gx, gy = g["goal"]
            margin = float(v2["mask_route_km"]) * (1 + st.get("lvl", 0))
            look = float(v2.get("mask_route_look_km", 0.0)) or None
            (nx, ny), plen = self._plan_route(zones, g, margin, look, a)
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

    # Ray colours per hit type (no-fly zone, sector boundary, other aircraft, own goal) and for "no hit in range".
    RAY_COLORS = [(220, 40, 40), (30, 150, 30), (255, 140, 0), (255, 255, 255)]
    RAY_MISS = (150, 150, 150)

    def render_rays(self, obs, lidar, ray_step=2):
        """Frame with the lidar rays of each live aircraft drawn on the scene (as in navigation-mappo-rl).
        A ray ends at its nearest hit (colour of the hit type) or at the lidar range (grey).
        ray_step: draw every n-th ray, so that the GIF stays readable."""
        from PIL import Image, ImageDraw
        frame = self.render()
        inner = self.env.unwrapped
        img = Image.fromarray(frame)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for a in self.agents:
            if a not in obs:
                continue
            g = obs[a][GEOM_KEY]
            x0, y0 = inner.projection.project(g["own_lat"], g["own_lon"])
            t, kind = lidar.nearest(obs[a])
            for r in range(0, lidar.n_rays, ray_step):
                hit = kind[r] >= 0
                length = t[r] if hit else lidar.max_range
                # ray angle: 0 = nose, positive = starboard = clockwise, as the aviation heading
                dx, dy = inner.projection.direction(g["own_hdg"] + lidar.angles_deg[r], length)
                col = self.RAY_COLORS[kind[r]] if hit else self.RAY_MISS
                draw.line([(x0, y0), (x0 + dx, y0 + dy)], fill=col + ((200,) if hit else (110,)), width=1)
                if hit:
                    draw.ellipse([x0 + dx - 2, y0 + dy - 2, x0 + dx + 2, y0 + dy + 2], fill=col + (255,))
        return np.asarray(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))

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


def lidar_cfg_from_args(args):
    """Lidar and token settings from the flags of scripts.train (also used by the JEPA scripts)."""
    return dict(n_rays=args.n_rays, fov_deg=args.fov_deg, max_range_km=args.max_range_km,
                zone_flag=bool(args.zone_flag), speed=bool(args.lidar_speed), ac_tokens=args.ac_tokens,
                zone_tokens=args.zone_tokens, act_tokens=args.act_tokens,
                edge_tokens=args.edge_tokens, ac_cpa=args.ac_cpa, map_px=args.map_px, map_range_km=args.map_range_km,
                route_token=getattr(args, "route_token", 0))


def obs_dims(lidar_cfg, history):
    tok = {k: int(lidar_cfg.get(k, 0)) for k in ["ac_tokens", "zone_tokens", "act_tokens", "edge_tokens", "ac_cpa",
                                                 "map_px", "route_token"]}   # values at the end of the state
    return dict(state_dim=state_dim(lidar_cfg.get("zone_flag", True)) * history + extra_dim(**tok), **tok,
                lidar_ch=(N_CHANNELS + int(bool(lidar_cfg.get("speed", False)))) * history, n_rays=lidar_cfg["n_rays"])


def potential(obs, time_penalty, speed):
    """Shaping potential: time penalty times the estimated seconds to the waypoint at `speed` m/s."""
    return time_penalty * float(np.asarray(obs["waypoint_distance"]).reshape(-1)[0]) * DIST_NORM_KM * 1000.0 / speed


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


def controller(obs, gain=1.0):
    """Scripted baseline: turn against the drift, no speed change. Gain 1 gives no oscillation."""
    return np.array([np.clip(-gain * float(obs["sin_drift"][0]), -1.0, 1.0), 0.0], dtype=np.float32)


def rollout_episode(env, policy_fn, seed, lidar, history, render=False, max_steps=400, rays=True, on_step=None):
    """One episode. policy_fn(raw obs by id, (state, lidar) by id) -> action by id.
    rays: draw the lidar rays on the frames (render only).
    on_step: called with no argument after the reset and after every step (for example to record tracks).
    Returns (metric rows by id, frames, turn actions by id)."""
    obs = env.reset(seed=seed)
    builders = {a: ObsBuilder(lidar, history) for a in obs}
    for a in obs:
        builders[a].reset(obs[a])
    grab = (lambda o: env.render_rays(o, lidar)) if rays else (lambda o: env.render())
    frames = [grab(obs)] if render else []
    if on_step is not None:
        on_step()
    ret, turns, rows, steps = {a: 0.0 for a in obs}, {a: [] for a in obs}, {}, 0
    while env.agents and steps < max_steps:
        live = list(env.agents)
        acts = policy_fn({a: obs[a] for a in live}, {a: builders[a].get() for a in live})
        obs, rew, term, trunc, infos = env.step(acts)
        steps += 1
        if render:
            frames.append(grab(obs))
        if on_step is not None:
            on_step()
        done_acts = getattr(env, "last_exec", None) or acts     # heading mask on: the executed actions
        for a in live:
            ret[a] += rew[a]
            turns[a].append(float(done_acts[a][0]))
            builders[a].push(obs[a], done_acts[a])
            if term[a] or trunc[a]:
                rows[a] = metrics_row(infos[a], ret[a])
    return rows, frames, turns


def turn_stats(turns):
    """Mean absolute turn (degrees per step at 45 degrees per unit) and the share of sign flips."""
    t = np.asarray(turns, dtype=np.float64)
    s = np.sign(t[np.abs(t) > 1e-3])
    flips = float((s[1:] != s[:-1]).mean()) if len(s) > 1 else 0.0
    return {"mean_abs_turn_deg": float(np.abs(t).mean() * 45.0) if len(t) else 0.0, "turn_sign_flip_rate": flips}


# ------------------------------------------------------------------ pool of environment processes
def _episode_seed(cfg, worker, episode):
    """Scenario seed of a new training flight. narrow (default, as before): 10 000 seeds per worker; a long run
    (more than 10 000 flights per worker) then flies the seeds of the next worker again. wide (2026-11-20, long
    runs): 1 000 000 seeds per worker and 100 000 000 per run seed (run seed <= 20, workers <= 100)."""
    if cfg["reset_seed"] is not None:
        return cfg["reset_seed"]
    if cfg.get("seed_layout", "narrow") == "wide":
        return 1000 + cfg["seed"] * 100_000_000 + worker * 1_000_000 + episode
    return 1000 + cfg["seed"] * 1_000_000 + worker * 10_000 + episode


def clean_flight(info):
    """Clean as in the leaderboard: goal reached, no intrusion, no restricted-area entry, no sector exit."""
    return (float(info["waypoint_reached"]) >= 1.0 and float(info["intrusion_events"]) == 0.0
            and float(info["restricted_area_events"]) == 0.0 and float(info["sector_exit_events"]) == 0.0
            and not info.get("cat_end"))


def _replay_update(pool, seed, info, was_replay, cfg):
    """Pool update after a flight. A start intrusion alone is not a failure to replay (not avoidable)."""
    i = dict(info)
    i["intrusion_events"] = i.get("intrusion_events_no_start", i["intrusion_events"])
    if clean_flight(i):
        pool.pop(seed, None)
        return
    if was_replay:
        if pool.get(seed, 0) >= int(cfg.get("replay_max", 3)):
            pool.pop(seed, None)
        return
    pool[seed] = 0
    while len(pool) > int(cfg.get("replay_cap", 256)):
        pool.pop(next(iter(pool)))


def _worker(conn, cfg, worker):
    import contextlib
    import io
    from .common import step_costs
    with contextlib.redirect_stdout(io.StringIO()):          # BlueSky start-up text
        env = FlightEnv(cfg["setting"], cfg["n_agents"], v2=cfg.get("v2"), cat_penalty=cfg.get("cat_penalty", 0.0),
                        cat_seed=cfg["seed"] * 1000 + worker + 13, fast_metrics=cfg.get("fast_metrics", False),
                        **cfg["reward"])
    lidar, K = Lidar(**cfg["lidar"]), cfg["history"]
    ids = env.ids
    N, dims = len(ids), obs_dims(cfg["lidar"], cfg["history"])
    st = {"obs": None, "builders": None, "ret": None, "episode": 0, "started": False}
    cost_keys = list(cfg.get("cost_keys", []))     # Lagrangian constraints (2026-11-13); empty = off
    C = len(cost_keys)

    def phi(o):
        return potential(o, cfg["reward"]["time_penalty"], cfg["shaping_speed"]) if cfg["shaping"] else 0.0

    # Failure replay (2026-11-19, single agent): the seeds of failed flights go into a pool of this worker; a share
    # replay_frac of the resets flies a pool seed again. A seed leaves the pool after a clean flight or replay_max
    # replays (unavoidable failures). New seeds keep the baseline sequence (the counter moves on new seeds only).
    replay_frac = float(cfg.get("replay_frac", 0.0))
    if replay_frac > 0.0:
        rrng = np.random.default_rng(cfg["seed"] * 1000 + worker + 7)
        pool = {}                                   # seed -> replays so far (insertion order = age)
        st.update(seed=None, replay=False)
    ws = (cfg.get("worker_state") or {}).get(worker)    # resume (2026-11-20): seed counter and replay pool
    if ws:
        st["episode"] = int(ws["episode"])
        if replay_frac > 0.0 and ws.get("pool"):
            pool.update({int(k): int(v) for k, v in ws["pool"].items()})

    hard = None                                    # hard start states (2026-11-25): saved states of the scenario
    if cfg.get("hard_pool") and cfg.get("hard_frac", 0.0) > 0.0:      # generator (claude_tools/jepa_hard_pool.py)
        import pickle
        with open(cfg["hard_pool"], "rb") as fh:
            hard = pickle.load(fh)["states"]
        hrng = np.random.default_rng(777 + 1000 * cfg["seed"] + worker)

    def do_reset():
        st["hard"] = False
        if hard is not None and env.env.unwrapped._np_random is not None and hrng.random() < cfg["hard_frac"]:
            env.env.unwrapped._np_random.bit_generator.state = hard[int(hrng.integers(len(hard)))]
            seed = None                                # the next scenario comes from the saved state
            st["hard"] = True
            if replay_frac > 0.0:
                st.update(seed=None, replay=False)
        elif replay_frac > 0.0 and pool and rrng.random() < replay_frac:
            seed = list(pool)[int(rrng.integers(len(pool)))]
            pool[seed] += 1
            st.update(seed=seed, replay=True)
        else:
            seed = _episode_seed(cfg, worker, st["episode"])
            st["episode"] += 1
            if replay_frac > 0.0:
                st.update(seed=seed, replay=False)
        st["obs"] = env.reset(seed=seed)
        st["builders"] = {a: ObsBuilder(lidar, K) for a in st["obs"]}
        for a in st["obs"]:
            st["builders"][a].reset(st["obs"][a])
        st["ret"] = {a: 0.0 for a in ids}
        st["cprev"] = {a: np.zeros(C) for a in ids}   # cumulative constraint metrics of the flight so far
        st["cs"] = {}                                  # callsign numbers of the flight (world-model loss)
        st["evprev"] = {}                              # cumulative event counts of the flight (violation heads)

    nb_on = bool(cfg.get("nb_ids", False))          # world-model loss (2026-11-25): aircraft index of each row
    free_on = bool(env.v2.get("heading_mask", 0)) and int(env.v2.get("mask_free_n", 0)) > 0
    ev_keys = list(cfg.get("ev_keys") or [])        # violation heads (2026-11-26): event metrics sent at each step
    gd_on = bool(cfg.get("gd_on", False))           # no-progress head (2026-11-26): progress measure of each decision
    trk_on = bool(cfg.get("trk_on", False))         # turn head (2026-11-26): track angle of the aircraft of each row

    def aircraft_row_ids(lidar, obs):               # as rl_tf.world_model.aircraft_row_ids (no torch in the worker)
        g = obs[GEOM_KEY]
        cs = g.get("aircraft_ids")
        ac = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        if not lidar.ac_tokens or cs is None or not len(ac):
            return []
        dist = np.linalg.norm(ac, axis=1)
        order = np.argsort(dist, kind="stable")
        order = order[dist[order] <= lidar.max_range + lidar.ac_radius][:lidar.ac_tokens]
        return [cs[i] for i in order]

    def pack(agents):
        state = np.zeros((N, dims["state_dim"]), dtype=np.float32)
        lid = np.zeros((N, dims["lidar_ch"], dims["n_rays"]), dtype=np.float32)
        alive = np.zeros(N, dtype=bool)
        nb = np.full((N, dims.get("ac_tokens", 0)), -1, dtype=np.int16) if nb_on else None
        trk = np.full((N, dims.get("ac_tokens", 0)), -1000.0, dtype=np.float32) if (nb_on and trk_on) else None
        for a in agents:
            i = ids.index(a)
            state[i], lid[i] = st["builders"][a].get()
            alive[i] = True
            if nb_on:                               # same observation as the newest frame of the builder
                cs = st.setdefault("cs", {})        # scripted aircraft (single agent): 100 + order of first sight
                rows_ = aircraft_row_ids(lidar, st["obs"][a])
                r = [ids.index(c) if c in ids else 100 + cs.setdefault(c, len(cs)) for c in rows_]
                nb[i, :len(r)] = r
                if trk is not None:                 # direction of the velocity of each row aircraft (as observed)
                    import bluesky as bs
                    for j_, c in enumerate(rows_):
                        k_ = bs.traf.id2idx(c)
                        if k_ >= 0:
                            trk[i, j_] = float(bs.traf.trk[k_])
        if trk is not None:
            return (state, lid, alive, nb, trk)
        return (state, lid, alive, nb) if nb_on else (state, lid, alive)

    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "ids":
                conn.send(ids)
            elif cmd == "reset":
                # The reference resets at the start of every rollout. Aircraft still flying are cut (not logged).
                cut = len(env.agents) if st["started"] else 0
                do_reset()
                st["started"] = True
                conn.send((pack(env.agents), cut))
            elif cmd == "step":
                # black_death semantics of the reference: a finished aircraft gets its terminal observation
                # once, then a zero observation and reward 0. The done flag is set only when the whole
                # environment ends (all aircraft finished or time limit), for every aircraft.
                live = list(env.agents)
                acts = {a: np.asarray(data[ids.index(a)], dtype=np.float32) for a in live}
                if gd_on:                              # goal distance (km) at this decision, before the step
                    gdm = np.full(N, -1.0, np.float32)
                    for a in live:
                        gr_ = env._geom[a].get("goal_real", env._geom[a]["goal"])
                        gdm[ids.index(a)] = float(np.hypot(gr_[0], gr_[1]))
                nobs, rew, te, tr, infos = env.step(acts)
                if gd_on and env.v2.get("mask_route", 0):   # route in use: the value of the progress guard (remaining
                    for a in live:                         # route length while the route is on, else goal distance)
                        h_ = env._route_stats.get(a, {}).get("hist")
                        if h_:
                            gdm[ids.index(a)] = float(h_[-1]) * NM2KM
                has_exec = env.last_exec is not None    # heading mask on (env.reset below clears last_exec)
                if has_exec:                      # history and learner get the executed actions
                    ex_all = np.asarray(data, dtype=np.float32).copy()
                    proj = np.zeros(N, dtype=bool)
                    for a in live:
                        i = ids.index(a)
                        proj[i] = float(env.last_exec[a][0]) != float(acts[a][0])
                        ex_all[i] = env.last_exec[a]
                        acts[a] = env.last_exec[a]
                r, p, pn = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
                episodes = []
                cost = np.zeros((N, C), np.float32)
                for a in live:
                    i = ids.index(a)
                    if C:
                        cost[i], st["cprev"][a] = step_costs(infos[a], st["cprev"][a], cost_keys)
                    r[i], p[i] = rew[a], phi(st["obs"][a])
                    pn[i] = 0.0 if te[a] else phi(nobs[a])
                    st["ret"][a] += rew[a]
                    st["builders"][a].push(nobs[a], acts[a])
                    if te[a] or tr[a]:
                        row = metrics_row(infos[a], st["ret"][a])
                        if "cat_end" in infos[a]:
                            row["cat_end"] = float(infos[a]["cat_end"])
                        if hard is not None:
                            row["hard"] = float(st["hard"])
                        if replay_frac > 0.0:
                            row["replay"] = float(st["replay"])
                            _replay_update(pool, st["seed"], infos[a], st["replay"], cfg)
                        episodes.append(row)
                st["obs"] = nobs
                done = not env.agents
                if done:
                    do_reset()
                    cur = pack(env.agents)
                else:
                    cur = pack(live)          # terminal observation of an aircraft that finished at this step
                msg = dict(cur=cur, rew=r, phi=p, phi_next=pn, done=np.full(N, done), episodes=episodes)
                if has_exec:
                    msg["exec"], msg["proj"] = ex_all, proj
                if ev_keys:                            # new events of this step per aircraft (violation heads)
                    evm = np.zeros((N, len(ev_keys)), np.float32)
                    for a in live:
                        evm[ids.index(a)], st["evprev"][a] = step_costs(infos[a], st["evprev"].get(a, np.zeros(len(ev_keys))), ev_keys)
                    msg["ev"] = evm
                if gd_on:
                    msg["gd"] = gdm
                if free_on:                            # share of free headings at the decision of this step (-1 = none)
                    fr = np.full(N, -1.0, np.float32)
                    for a in live:
                        fr[ids.index(a)] = getattr(env, "_free", {}).get(a, -1.0)
                    msg["free"] = fr
                if C:
                    msg["cost"] = cost
                conn.send(msg)
            elif cmd == "cat_prob":               # random CaT: effective from the next step
                env.set_cat_prob(data)
                conn.send(True)
            elif cmd == "density":                # curriculum: effective from the next reset
                env.set_density(*data)
                conn.send(True)
            elif cmd == "snapshot":               # resume state of this worker (2026-11-20)
                conn.send({"episode": st["episode"], "pool": dict(pool) if replay_frac > 0.0 else None})
            elif cmd == "close":
                env.close()
                conn.close()
                return
    except (EOFError, KeyboardInterrupt):
        pass


class VecEnv:
    """E environment processes, stepped in lock-step. Arrays have the shape [E, N, ...]."""

    def __init__(self, cfg, n_envs):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, cfg, w), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.conns[0].send(("ids", None))
        self.ids = self.conns[0].recv()
        self.n_envs, self.n_agents = n_envs, len(self.ids)

    @staticmethod
    def _stack(packs):
        return tuple(np.stack(x) for x in zip(*packs))

    def reset(self):
        """Returns (state, lidar, alive) and the count of aircraft-episodes cut by this reset."""
        for c in self.conns:
            c.send(("reset", None))
        res = [c.recv() for c in self.conns]
        return self._stack([r[0] for r in res]), sum(r[1] for r in res)

    def step(self, actions):
        """actions [E, N, 2] -> dict of arrays [E, N, ...] and the list of finished episodes."""
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        out = {k: np.stack([r[k] for r in res]) for k in ["rew", "phi", "phi_next", "done"]}
        out["cur"] = self._stack([r["cur"] for r in res])
        out["episodes"] = [e for r in res for e in r["episodes"]]
        if "cost" in res[0]:                           # Lagrangian: [E, N, C] cost of this step
            out["cost"] = np.stack([r["cost"] for r in res])
        if "ev" in res[0]:                             # violation heads: new events [E, N, 3]
            out["ev"] = np.stack([r["ev"] for r in res])
        if "gd" in res[0]:                             # no-progress head: progress measure [E, N]
            out["gd"] = np.stack([r["gd"] for r in res])
        if "free" in res[0]:                           # trap target: free-heading share [E, N]
            out["free"] = np.stack([r["free"] for r in res])
        if "exec" in res[0]:                           # heading mask: executed actions [E, N, 2], projected [E, N]
            out["exec"], out["proj"] = np.stack([r["exec"] for r in res]), np.stack([r["proj"] for r in res])
        return out

    def set_cat_prob(self, p):
        """Random CaT: all workers use the new probability from their next step on."""
        for c in self.conns:
            c.send(("cat_prob", float(p)))
        for c in self.conns:
            c.recv()

    def set_density(self, n_intruders, n_obstacles):
        """Curriculum: all workers use the new counts from their next reset on."""
        for c in self.conns:
            c.send(("density", (n_intruders, n_obstacles)))
        for c in self.conns:
            c.recv()

    def snapshot(self):
        """Resume state of the workers {worker: {"episode", "pool"}} (2026-11-20). The random generators of the
        workers are not saved, so a resumed run is not bit-identical to a run without a stop."""
        for c in self.conns:
            c.send(("snapshot", None))
        return {w: c.recv() for w, c in enumerate(self.conns)}

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
