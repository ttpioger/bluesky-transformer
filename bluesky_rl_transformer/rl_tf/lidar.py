"""Lidar for the BlueSky competition task, cast on the exact simulator geometry (as the reference).

The reference method (avbiswas/navigation-mappo-rl, nav/ray_intersection.py and nav/environment.py)
casts its rays on the exact shapes of its simulator. Each ray keeps only its nearest hit of any type.
The hit goes into one of 3 channels (obstacle, boundary, agent); the other channels stay 0.
A ray whose nearest hit is the own goal gives 0 in all channels. Value: max_range - t.

This module does the same on BlueSky. FlightEnv (envs.py) adds the key GEOM_KEY to each observation:
- "zones":    list of [V, 2] arrays, the no-fly zone polygons (scenario.obstacles vertices);
- "sector":   [S, 2] array, the sector polygon (scenario.sector, all points);
- "aircraft": [M, 2] array, the other aircraft, each a disc with the intrusion radius (5 NM);
- "goal":     [2] array, the own waypoint, a disc with the capture radius ("goal_radius", km).
Frame: own aircraft at the origin, x = nose, y = starboard, unit km.

Ray value: closeness = 1 - t / max_range, i.e. (max_range - t) / max_range, the reference value divided
by the constant max_range. Inside a disc, the ray gives the distance to the exit point (reference rule).
Inside a zone polygon, the ray gives the distance to the polygon edge where it leaves the zone.
"""
from __future__ import annotations
import numpy as np

NM2KM = 1.852
DEG2KM = 111.32                                        # flat-earth factor of core/rendering.py
DIST_NORM_KM = 170.0                                   # waypoint distance unit of the observation (potential shaping)
GEOM_KEY = "lidar_geometry"
N_CHANNELS = 3                                         # zone, boundary, aircraft (as the reference)
AC_FEATURES = 6                                        # aircraft token: x, y, vx, vy, distance, closing speed
ZONE_FEATURES = 11                                     # restricted-area token, see Lidar.zone_tokens_vec
GOAL_FEATURES = 6                                      # goal token: x, y, distance, cos and sin of the bearing, time left
ACT_FEATURES = 2                                       # action-history token: turn, speed
CPA_FEATURES = 2                                       # more aircraft-token values: time to the closest point, distance there
CPA_NORM_S = 300.0                                     # time unit of the closest-point value (30 decision steps)
EDGE_FEATURES = 6                                      # sector-edge token, see Lidar.edge_tokens_vec
SPEED_NORM_MS = 350.0                                  # closing-speed unit: largest value measured was 314 m/s (2026-11-12)
MAP_CHANNELS = 3                                       # map image: restricted area, outside the sector, goal
MAP_SUPERSAMPLE = 2                                    # map image: S x S sample points per pixel (area share per pixel)
N_TYPES = 4                                            # the 3 channels + the own goal (no channel)
TYPE_NAMES = ["zone", "boundary", "aircraft", "goal"]
OWN_KEYS = ["airspeed", "inside_sector", "cos_drift", "sin_drift", "waypoint_distance"]
STATE_DIM = len(OWN_KEYS) + 2                          # own features + previous action (turn, speed)


def state_dim(zone_flag=True):
    """Size of the own state of one frame. zone_flag adds the inside-zone flag (2026-11-11)."""
    return STATE_DIM + int(bool(zone_flag))


def map_len(map_px=0):
    """Size of the map block at the end of the state: the time-left share, then MAP_CHANNELS x P x P pixels. 0 if off."""
    p = int(map_px)
    return 1 + MAP_CHANNELS * p * p if p else 0


def extra_dim(ac_tokens=0, zone_tokens=0, act_tokens=0, edge_tokens=0, ac_cpa=0, map_px=0, route_token=0):
    """Size of the token values at the end of the state array. Order: K aircraft rows and K flags; Z restricted-area
    rows, Z flags and one goal row; H action rows and H flags; E sector-edge rows and E flags; the map block.
    ac_cpa = 1: each aircraft row has CPA_FEATURES more values."""
    k, z, h, e = int(ac_tokens), int(zone_tokens), int(act_tokens), int(edge_tokens)
    return (k * (AC_FEATURES + CPA_FEATURES * int(bool(ac_cpa)) + 1)
            + (z * (ZONE_FEATURES + 1) + GOAL_FEATURES * (1 + int(bool(route_token))) if z else 0)
            + h * (ACT_FEATURES + 1) + e * (EDGE_FEATURES + 1) + map_len(map_px))


def token_cfg(a):
    """Token options from the arguments of a checkpoint. A key that is not there is 0 (checkpoint from before the flag)."""
    return dict(ac_tokens=int(a.get("ac_tokens", 0)), zone_tokens=int(a.get("zone_tokens", 0)),
                act_tokens=int(a.get("act_tokens", 0)), edge_tokens=int(a.get("edge_tokens", 0)),
                ac_cpa=int(a.get("ac_cpa", 0)), map_px=int(a.get("map_px", 0)), route_token=int(a.get("route_token", 0)),
                map_range_km=float(a.get("map_range_km", 150.0)))


def ray_circles(u, c, r):
    """Distance along each ray to each circle, reference rule (nav/ray_intersection.py):
    the first crossing with t >= 0; inside the circle this is the exit point.
    u: [R, 2] unit vectors, c: [M, 2], r: [M]. Returns [R, M]; inf = no hit."""
    if len(r) == 0:
        return np.full((u.shape[0], 0), np.inf)
    b = u @ c.T                                        # [R, M] projection of the centre on the ray
    cc = (c * c).sum(1) - r * r                        # [M]; negative = origin inside
    disc = b * b - cc[None, :]
    sq = np.sqrt(np.maximum(disc, 0.0))
    t1, t2 = b - sq, b + sq
    ok = disc >= 0.0
    return np.where(ok & (t1 >= 0.0), t1, np.where(ok & (t2 >= 0.0), t2, np.inf))


def ray_segments(u, p, q):
    """Distance along each ray to each segment p->q. u: [R, 2], p and q: [M, 2]. Returns [R, M]."""
    if len(p) == 0:
        return np.full((u.shape[0], 0), np.inf)
    d = q - p                                          # [M, 2]
    denom = u[:, 0:1] * d[None, :, 1] - u[:, 1:2] * d[None, :, 0]         # cross(u, d)  [R, M]
    p_x_d = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0])[None, :]              # cross(p, d)  [1, M]
    p_x_u = p[None, :, 0] * u[:, 1:2] - p[None, :, 1] * u[:, 0:1]         # cross(p, u)  [R, M]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p_x_d / denom
        s = p_x_u / denom
    ok = (np.abs(denom) > 1e-12) & (t >= 0.0) & (s >= 0.0) & (s <= 1.0)
    return np.where(ok, t, np.inf)


def polygon_edges(polys):
    """List of closed polygons [V, 2] -> start and end points of all edges, [M, 2] each."""
    if not polys:
        return np.zeros((0, 2)), np.zeros((0, 2))
    p = np.concatenate([np.asarray(v, dtype=np.float64) for v in polys])
    q = np.concatenate([np.roll(np.asarray(v, dtype=np.float64), -1, axis=0) for v in polys])
    return p, q


def points_in_polygon(pts, v):
    """Even-odd rule for many points at once. pts [P, 2], v [V, 2] closed polygon. Returns [P] bool."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    if len(v) < 3:
        return np.zeros(len(pts), dtype=bool)
    # Speed (2026-11-26): only the points near the bounding box go to the full test. A point with y outside
    # [ymin, ymax] spans no edge; a point left of xmin - EPS counts every spanning edge (an even count for a
    # closed polygon); a point right of xmax + EPS counts none. All three give False, the same as the full test.
    pts = np.asarray(pts, dtype=np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    near = ((pts[:, 0] >= lo[0] - _BB_EPS) & (pts[:, 0] <= hi[0] + _BB_EPS)
            & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
    if not near.all():
        out = np.zeros(len(pts), dtype=bool)
        if near.any():
            out[near] = _points_in_polygon_full(pts[near], v)
        return out
    return _points_in_polygon_full(pts, v)


_BB_EPS = 1e-6     # km; far above the rounding error of the crossing x (about 1e-13 km at these scales)


def _points_in_polygon_full(pts, v):
    """The even-odd test of points_in_polygon without the bounding-box filter (the original code)."""
    p, q = v, np.roll(v, -1, axis=0)
    py = pts[:, 1:2]
    span = (p[None, :, 1] > py) != (q[None, :, 1] > py)                  # [P, V] the edge crosses the line y = py
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = p[None, :, 0] + (py - p[None, :, 1]) * (q[None, :, 0] - p[None, :, 0]) / (q[None, :, 1] - p[None, :, 1])
    return ((span & (pts[:, 0:1] < xc)).sum(axis=1) % 2) == 1


def inflate_polygon(v, margin_km):
    """Test-time safety margin (2026-11-19): the polygon v [V, 2] (km) grown by margin_km on all sides, mitre joins
    (corners stay corners, mitre limit 2). margin_km <= 0 returns v unchanged."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    if margin_km <= 0.0 or len(v) < 3:
        return v
    from shapely.geometry import Polygon
    g = Polygon(v).buffer(float(margin_km), join_style="mitre", mitre_limit=2.0)
    return np.asarray(g.exterior.coords, dtype=np.float64)[:-1]


def zone_distance(polys):
    """Distance (km) from the own aircraft (origin) to the nearest restricted-area edge; 0 inside an area;
    inf without areas."""
    best = np.inf
    for v in polys:
        v = np.asarray(v, dtype=np.float64).reshape(-1, 2)
        if len(v) < 3:
            continue
        if points_in_polygon(np.zeros((1, 2)), v)[0]:
            return 0.0
        p, d = v, np.roll(v, -1, axis=0) - v
        s = np.clip(-(p * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p + s[:, None] * d, axis=1).min()))
    return best


def to_own_frame(lat, lon, lat0, lon0, hdg_deg):
    """Flat-earth lat/lon (degrees) -> own frame km (x = nose, y = starboard). Heading: 0 = north, clockwise."""
    east = (np.asarray(lon, dtype=np.float64) - lon0) * np.cos(np.deg2rad(lat0)) * DEG2KM
    north = (np.asarray(lat, dtype=np.float64) - lat0) * DEG2KM
    h = np.deg2rad(hdg_deg)
    return np.stack([east * np.sin(h) + north * np.cos(h), east * np.cos(h) - north * np.sin(h)], axis=-1)


class Lidar:
    def __init__(self, n_rays=120, fov_deg=360.0, max_range_km=100.0, ac_radius_km=5.0 * NM2KM, zone_flag=True,
                 speed=False, ac_tokens=0, zone_tokens=0, act_tokens=0, edge_tokens=0, ac_cpa=0, map_px=0,
                 map_range_km=150.0, route_token=0):
        self.route_token = int(route_token)            # > 0 (2026-11-22): one route row after the goal row, margin km
        self.n_rays, self.fov_deg, self.max_range, self.ac_radius = n_rays, fov_deg, max_range_km, ac_radius_km
        self.zone_flag = bool(zone_flag)               # the own state has the inside-zone flag
        self.speed = bool(speed)                       # 4th channel: closing speed of the aircraft that the ray hits
        self.n_channels = N_CHANNELS + int(self.speed)
        self.ac_tokens = int(ac_tokens)                # aircraft tokens: the K nearest aircraft that the lidar can see
        self.zone_tokens = int(zone_tokens)            # restricted-area tokens: the Z nearest areas, plus one goal token
        self.act_tokens = int(act_tokens)              # action-history tokens: the last H own actions (ObsBuilder)
        self.edge_tokens = int(edge_tokens)            # sector-edge tokens: E direction bins around the aircraft
        self.ac_cpa = int(bool(ac_cpa))                # aircraft tokens also give the closest point of approach
        self.ac_f = AC_FEATURES + CPA_FEATURES * self.ac_cpa
        self.map_px, self.map_range = int(map_px), float(map_range_km)   # map image (2026-11-13), see map_vec
        if self.map_px:
            n, s = self.map_px * MAP_SUPERSAMPLE, self.map_range * 2.0 / (self.map_px * MAP_SUPERSAMPLE)
            c = (np.arange(n) + 0.5) * s
            x, y = np.meshgrid(self.map_range - c, c - self.map_range, indexing="ij")   # row 0 = ahead, col 0 = port
            self.map_pts = np.stack([x.ravel(), y.ravel()], axis=1)                     # sample points, own frame km
        if fov_deg >= 360.0:
            ang = -180.0 + 360.0 * np.arange(n_rays) / max(n_rays, 1)  # ring, no doubled ray; n_rays 0 = no lidar
        else:
            ang = np.linspace(-fov_deg / 2.0, fov_deg / 2.0, n_rays)
        self.angles_deg = ang                                           # 0 = nose, positive = starboard
        a = np.deg2rad(ang)
        self.u = np.stack([np.cos(a), np.sin(a)], axis=1)

    def distances(self, obs):
        """Nearest hit distance per object type and ray, km. [4, R] (zone, boundary, aircraft, goal); inf = no hit."""
        g = obs[GEOM_KEY]
        out = np.full((N_TYPES, self.n_rays), np.inf)
        p, q = polygon_edges(g["zones"])
        if len(p):
            out[0] = ray_segments(self.u, p, q).min(axis=1)
        p, q = polygon_edges([g["sector"]])
        if len(p):
            out[1] = ray_segments(self.u, p, q).min(axis=1)
        ac = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        if len(ac):
            out[2] = ray_circles(self.u, ac, np.full(len(ac), self.ac_radius)).min(axis=1)
        out[3] = ray_circles(self.u, np.asarray(g["goal"], dtype=np.float64).reshape(1, 2),
                             np.array([float(g["goal_radius"])]))[:, 0]
        return out

    def nearest(self, obs):
        """Reference rule: per ray the nearest hit within range. Returns (t km [R], type index [R]; -1 = no hit)."""
        d = self.distances(obs)
        kind = d.argmin(axis=0)
        t = d[kind, np.arange(self.n_rays)]
        kind = np.where(t <= self.max_range, kind, -1)
        return t, kind

    def scan(self, obs):
        """Closeness in [0, 1], one non-zero channel per ray at most. [3, R] float32.
        With speed: [4, R]; channel 3 = closing speed of the aircraft that the ray hits, in [-1, 1]."""
        t, kind = self.nearest(obs)
        out = np.zeros((self.n_channels, self.n_rays), dtype=np.float32)
        r = np.flatnonzero((kind >= 0) & (kind < N_CHANNELS))          # goal hits and misses stay 0
        out[kind[r], r] = (1.0 - t[r] / self.max_range).astype(np.float32)
        if self.speed:
            out[N_CHANNELS] = self.closing_speed(obs, kind)
        return out

    def aircraft_tokens(self, obs):
        """The K = ac_tokens nearest other aircraft whose 5 NM disc is within the lidar radius, nearest first.
        Returns [K * AC_FEATURES + K] float32: K rows of (x, y, vx, vy, distance, closing speed), then K flags
        (1 = a real aircraft, 0 = empty row). Own frame (x = nose, y = starboard). Positions and the distance are
        divided by (lidar radius + disc radius); velocities (other minus own) and the closing speed by
        SPEED_NORM_MS. Empty rows are 0.
        With ac_cpa: 2 more values per row, for straight flight of the two aircraft at the velocities of now:
        the time to the closest point (0 if the aircraft goes away; divided by CPA_NORM_S, at most 2) and the
        distance at that point (divided as the positions). The row size is then self.ac_f = 8."""
        K = self.ac_tokens
        feat, flag = np.zeros((K, self.ac_f), dtype=np.float32), np.zeros(K, dtype=np.float32)
        g = obs[GEOM_KEY]
        ac = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        if K and len(ac):
            vel = g.get("aircraft_vel")
            vel = np.zeros_like(ac) if vel is None else np.asarray(vel, dtype=np.float64).reshape(-1, 2)
            reach = self.max_range + self.ac_radius
            dist = np.linalg.norm(ac, axis=1)
            order = np.argsort(dist, kind="stable")
            order = order[dist[order] <= reach][:K]
            n = len(order)
            if n:
                c, v, d = ac[order], vel[order], np.maximum(dist[order], 1e-9)
                closing = -(c * v).sum(axis=1) / d
                feat[:n, :AC_FEATURES] = np.concatenate(
                    [c / reach, np.clip(v / SPEED_NORM_MS, -2.0, 2.0), (d / reach)[:, None],
                     np.clip(closing / SPEED_NORM_MS, -1.0, 1.0)[:, None]], axis=1)
                if self.ac_cpa:                                            # c in km, v in m/s
                    t = np.clip(-(c * 1000.0 * v).sum(axis=1) / np.maximum((v * v).sum(axis=1), 1e-9),
                                0.0, 2.0 * CPA_NORM_S)
                    d_cpa = np.linalg.norm(c + v * t[:, None] / 1000.0, axis=1)
                    feat[:n, AC_FEATURES:] = np.stack([t / CPA_NORM_S, d_cpa / reach], axis=1)
                flag[:n] = 1.0
        return np.concatenate([feat.reshape(-1), flag])

    def map_vec(self, obs):
        """Map image (2026-11-13): the fixed map around the own aircraft, own frame, square of side 2 * map_range km.
        Row 0 is the side ahead of the nose, column 0 the port side; the own aircraft is at the centre.
        Channels: 0 = share of the pixel inside a restricted area; 1 = share of the pixel outside the sector;
        2 = goal: the goal point is split over the 4 nearest pixel centres (bilinear weights, sum 1; a weight
        outside the image is dropped, so a goal far outside the image gives 0). Shares come from
        MAP_SUPERSAMPLE x MAP_SUPERSAMPLE sample points per pixel. Other aircraft are not in the image (they move:
        the aircraft tokens and the lidar have them).
        Returns [1 + MAP_CHANNELS * P * P] float32: the share of the episode time that is left (it was in the goal
        row of the zone tokens), then the image, channel first."""
        P, S = self.map_px, MAP_SUPERSAMPLE
        g = obs[GEOM_KEY]
        img = np.zeros((MAP_CHANNELS, P, P), dtype=np.float32)
        pool = lambda m: m.reshape(P, S, P, S).mean(axis=(1, 3))
        zone = np.zeros(len(self.map_pts), dtype=bool)
        for poly in g["zones"]:
            zone |= points_in_polygon(self.map_pts, poly)
        img[0] = pool(zone.astype(np.float32))
        img[1] = pool((~points_in_polygon(self.map_pts, g["sector"])).astype(np.float32))
        h = 2.0 * self.map_range / P
        gx, gy = np.asarray(g["goal"], dtype=np.float64).reshape(2)
        u, v = (self.map_range - gx) / h - 0.5, (gy + self.map_range) / h - 0.5         # pixel coordinates of the goal
        i0, j0 = int(np.floor(u)), int(np.floor(v))
        for i, wi in ((i0, 1.0 - (u - i0)), (i0 + 1, u - i0)):
            for j, wj in ((j0, 1.0 - (v - j0)), (j0 + 1, v - j0)):
                if 0 <= i < P and 0 <= j < P:
                    img[2, i, j] += wi * wj
        return np.concatenate([np.array([g.get("time_left", 1.0)], dtype=np.float32), img.reshape(-1)])

    def zone_tokens_vec(self, obs):
        """The Z = zone_tokens nearest restricted areas (all areas of the scenario, no range limit), nearest first,
        then one goal row. Returns [Z * ZONE_FEATURES + Z + GOAL_FEATURES] float32.
        One area row, own frame (x = nose, y = starboard), lengths divided by DIST_NORM_KM:
          0-1  x, y of the nearest point of the area edge;      2  distance to that point;
          3-5  cos, sin of the bearing of the port-side end of the area as seen from the own aircraft, and the
               distance to that corner;                          6-8  the same for the starboard-side end;
          9    1 = the straight line to the goal crosses the area (or the own aircraft is inside it);
          10   1 = the own aircraft is inside the area.
        The two ends are the corners with the smallest and the largest bearing relative to the bearing of the area
        centre. For an area that goes around the own aircraft by more than 180 degrees this is approximate.
        Then Z flags (1 = a real area, 0 = empty row). Goal row: x, y, distance (divided by DIST_NORM_KM), cos and
        sin of the bearing, share of the episode time that is left (geometry key "time_left", 1 if not there)."""
        Z = self.zone_tokens
        feat, flag = np.zeros((Z, ZONE_FEATURES), dtype=np.float32), np.zeros(Z, dtype=np.float32)
        g = obs[GEOM_KEY]
        goal = np.asarray(g["goal"], dtype=np.float64).reshape(2)
        gd = float(np.linalg.norm(goal))
        rows = []
        # Speed (2026-11-20): the edge geometry and the two ray tests run once for all areas (one array of all
        # edges); only the bearings and the per-area choices stay in the loop. The element-wise operations are the
        # same as before, so the output is bit-identical (scripts.check_fast_path). Transcendental functions
        # (arctan2, cos, sin) and the 1-D norms keep their old per-area calls.
        vs = [np.asarray(poly, dtype=np.float64).reshape(-1, 2) for poly in g["zones"]]
        if vs:
            P = np.concatenate(vs)
            Q = np.concatenate([np.roll(v, -1, axis=0) for v in vs])
            D = Q - P
            S = np.clip(-(P * D).sum(1) / np.maximum((D * D).sum(1), 1e-12), 0.0, 1.0)
            C = P + S[:, None] * D                                         # nearest point of each edge
            DIST = np.linalg.norm(C, axis=1)
            NOSE = np.isfinite(ray_segments(np.array([[1.0, 0.0]]), P, Q)[0])
            GOAL = (ray_segments((goal / gd)[None], P, Q)[0] <= gd) if gd > 1e-9 else None
            ends = np.cumsum([len(v) for v in vs])
        for k, v in enumerate(vs):
            a, b = (int(ends[k - 1]) if k else 0), int(ends[k])
            c, dist = C[a:b], DIST[a:b]
            j = int(dist.argmin())
            inside = int(NOSE[a:b].sum()) % 2 == 1
            cen = v.mean(axis=0)
            ang = np.arctan2(v[:, 1], v[:, 0])                             # positive = starboard
            rel = (ang - np.arctan2(cen[1], cen[0]) + np.pi) % (2.0 * np.pi) - np.pi
            il, ir = int(rel.argmin()), int(rel.argmax())
            blocks = inside or (GOAL is not None and bool(GOAL[a:b].any()))
            n = DIST_NORM_KM
            rows.append((dist[j], [c[j, 0] / n, c[j, 1] / n, dist[j] / n,
                                   np.cos(ang[il]), np.sin(ang[il]), np.linalg.norm(v[il]) / n,
                                   np.cos(ang[ir]), np.sin(ang[ir]), np.linalg.norm(v[ir]) / n,
                                   float(blocks), float(inside)]))
        order = np.argsort([r[0] for r in rows], kind="stable")[:Z] if rows else []
        for i, j in enumerate(order):
            feat[i], flag[i] = rows[j][1], 1.0
        bearing = goal / gd if gd > 1e-9 else np.array([1.0, 0.0])
        goal_row = np.array([goal[0] / DIST_NORM_KM, goal[1] / DIST_NORM_KM, gd / DIST_NORM_KM, bearing[0], bearing[1],
                             float(g.get("time_left", 1.0))], dtype=np.float32)
        if self.route_token:                           # route token (2026-11-22, rl_tf/route.py): the point 10 km ahead
            from .route import route_point             # on the shortest path around the areas grown by route_token km
            r = route_point(g["zones"], goal, float(self.route_token), g.get("sector"))
            rd = float(np.linalg.norm(r))
            rb = r / rd if rd > 1e-9 else np.array([1.0, 0.0])
            via = float(np.linalg.norm(r - goal) > 1e-6)   # 1 = the route leaves the straight line to the goal
            route_row = np.array([r[0] / DIST_NORM_KM, r[1] / DIST_NORM_KM, rd / DIST_NORM_KM, rb[0], rb[1], via],
                                 dtype=np.float32)
            return np.concatenate([feat.reshape(-1), flag, goal_row, route_row])
        return np.concatenate([feat.reshape(-1), flag, goal_row])

    def edge_tokens_vec(self, obs):
        """Sector-edge tokens: the circle around the own aircraft is cut into E = edge_tokens direction bins of equal
        width (bin 0 is centred on the nose, then clockwise). Each bin gives the nearest point of the sector edge
        whose bearing is in the bin (no range limit). The candidate points are the nearest point of each edge
        segment of the sector polygon. Returns [E * EDGE_FEATURES + E] float32.
        One row, own frame: x, y of the point and its distance (divided by DIST_NORM_KM), cos and sin of its bearing,
        and 1 if the own aircraft is outside the sector. Then E flags (1 = the bin has a point, 0 = empty row)."""
        E = self.edge_tokens
        feat, flag = np.zeros((E, EDGE_FEATURES), dtype=np.float32), np.zeros(E, dtype=np.float32)
        v = np.asarray(obs[GEOM_KEY]["sector"], dtype=np.float64).reshape(-1, 2)
        if E and len(v) >= 2:
            p, d = v, np.roll(v, -1, axis=0) - v
            s = np.clip(-(p * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
            c = p + s[:, None] * d                                         # nearest point of each edge segment
            dist = np.linalg.norm(c, axis=1)
            ang = np.arctan2(c[:, 1], c[:, 0])                             # positive = starboard
            width = 2.0 * np.pi / E
            bins = (np.floor(((ang + width / 2.0) % (2.0 * np.pi)) / width).astype(int)) % E
            outside = 1.0 - float(np.asarray(obs["inside_sector"]).reshape(-1)[0])
            for b in range(E):
                m = np.flatnonzero(bins == b)
                if len(m):
                    j = m[dist[m].argmin()]
                    n = DIST_NORM_KM
                    feat[b] = [c[j, 0] / n, c[j, 1] / n, dist[j] / n, np.cos(ang[j]), np.sin(ang[j]), outside]
                    flag[b] = 1.0
        return np.concatenate([feat.reshape(-1), flag])

    def closing_speed(self, obs, kind):
        """Per ray whose nearest hit is an aircraft: the rate at which the distance between the own aircraft and
        that aircraft decreases, divided by SPEED_NORM_MS and clipped to [-1, 1]. Positive = it comes nearer.
        Other rays: 0. Needs "aircraft_vel" ([M, 2], velocity of each aircraft minus the own velocity, own
        frame, m/s) in the geometry; without it the channel is 0."""
        out = np.zeros(self.n_rays, dtype=np.float32)
        g = obs[GEOM_KEY]
        r = np.flatnonzero(kind == 2)
        vel = g.get("aircraft_vel")
        if len(r) == 0 or vel is None:
            return out
        ac = np.asarray(g["aircraft"], dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(vel, dtype=np.float64).reshape(-1, 2)
        m = ray_circles(self.u[r], ac, np.full(len(ac), self.ac_radius)).argmin(axis=1)     # the aircraft of each ray
        dist = np.maximum(np.linalg.norm(ac[m], axis=1), 1e-9)
        closing = -(ac[m] * vel[m]).sum(axis=1) / dist                                      # m/s
        out[r] = np.clip(closing / SPEED_NORM_MS, -1.0, 1.0).astype(np.float32)
        return out


def inside_zone(obs):
    """1.0 if the own aircraft (origin of the own frame) is inside a no-fly zone polygon, else 0.0.
    Even-odd rule: a ray from the origin crosses the polygon edges an odd number of times."""
    u = np.array([[1.0, 0.0]])
    for z in obs[GEOM_KEY]["zones"]:
        p, q = polygon_edges([z])
        if int(np.isfinite(ray_segments(u, p, q)).sum()) % 2 == 1:
            return 1.0
    return 0.0


def own_state(obs, prev_action, zone_flag=False):
    """Own-aircraft state of one frame: 5 own features, the inside-zone flag (if zone_flag), the previous
    action. [7] or [8] float32."""
    own = [float(np.asarray(obs[k]).reshape(-1)[0]) for k in OWN_KEYS]
    if zone_flag:
        own.append(inside_zone(obs))
    return np.asarray(own + [float(prev_action[0]), float(prev_action[1])], dtype=np.float32)
