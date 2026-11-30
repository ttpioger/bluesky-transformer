# Route planner (visibility graph + Dijkstra)

Code: `rl_tf/route.py` (`route_plan`, `_graph_route`, `_lookahead`) and `rl_tf/envs.py` (`_route_ref`, `_plan_route`).
The planner is geometry and graph search. It has no learned weights. It is not part of the safety shield: it is
part of the policy's input and action, also in the "policy alone (no shield)" rows and video panels.

## 1. Place in the system

| Layer | Type | Job |
|---|---|---|
| Route planner | geometric, not learned | path around the restricted areas to the goal |
| Policy (`sa_route_ft_final.pt`) | transformer, reinforcement learning | heading and speed around that path; avoids traffic |
| Safety shield | rules | checks each heading before execution; corrects it or uses a trap fallback |

The planner sees only the static areas, the sector and the goal. It does not see other aircraft.

## 2. Algorithm (each decision, every 10 s, in the aircraft frame)

1. Inside an area: no plan; the reference is the goal (the aircraft flies out).
2. Grow each area by the margin m (SA 3 km, MA 5 km). The corners of the grown areas are the graph nodes.
   A second set, grown by 0.9 m, is used to test the edges (`CHECK_FRAC = 0.9`), so an edge may touch a node corner.
3. Quick test: if the straight line to the goal crosses no area, the reference is the goal. No detour.
4. Nodes: the aircraft, the goal, and each grown-area corner that is not inside another area and is inside the sector.
5. Edges: every node pair whose straight segment crosses no edge of the 0.9 m areas, and whose midpoint is not inside
   one (this removes chords through concave areas). Edge weight = length (km).
6. Shortest path: Dijkstra from the goal over this visibility graph. The path from the aircraft follows the best next
   node to the goal.
7. Route point: the point 10 km ahead along the path (`LOOKAHEAD_KM`, pure pursuit). A point that moves ahead keeps
   the aircraft from aiming at a corner it cannot turn around, and from turning back to a corner behind it.
8. If the aircraft or the goal is too near an area for margin m, the planner tries m / 2, then m / 4 (`MARGINS`).
   If no margin gives a path, the reference is the goal.

## 3. How the policy uses it

- Action mapping (`action_map = goal`): the heading action is an offset from the bearing to the route point.
  Action 0 = fly toward the route point.
- Observation (`mask_route_obs = 2`): the policy sees the route point direction at the remaining path length.
- Progress measure (`mask_route_progress = 1`): progress = remaining path length, so a detour counts as progress.
- Training: stage `sa_route_ft` (2 M steps) fine-tuned the policy with the planner on, from `sa_v2m_soft_c2L_lrd_avg5`.
  Validation clean (seeds 7 / 11, 100 episodes each) rose from 81.5 % to 85.0 % in this stage (`figures/val_sa_chain.txt`).

## 4. Guards and options in the final sets

- Progress guard: if the goal distance (or path length) does not fall by 3 NM over 60 decisions (`ROUTE_WINDOW`,
  `ROUTE_MIN_PROGRESS_NM`), the flight is stuck. With `--mask-route-guard 2` (both final sets) the planner moves to the
  next route option (smaller margin) and starts a new window. Reason: in the smoke run of 2026-11-22 some flights
  circled until the time limit.
- Time budget (`--mask-route-budget 0.8`, both final sets): a plan may use at most 80 % of the distance the aircraft can
  still fly. Otherwise a smaller margin is tried (margin, / 2, / 4).
- MA only: one-way rule for passages narrower than 30 km (`--mask-route-oneway-km 30`), dead-end test 25 km
  (`--mask-deadend-km 25`), area crossing toward the goal and goal rescue (`--mask-area-goal 2`, `--mask-rescue 1.5`).

## 5. Why it exists, and its limits

- Diagnosis of 2026-11-22 (seeds 7 / 11): about 95 % of the area entries with the heading mask came after a mask
  fallback. The aircraft flew straight at the goal until an area was near, then no free heading was left.
  The planner makes it turn early, toward the tangent of the area.
- Limits:
  - It does not see traffic. Separation is the job of the policy and the shield.
  - Long detours cost time. Most MA goal misses came from the planner (long routes, margin list); the goal rescue
    removes most of them (`GOAL_RESCUE.md`).
  - Its margin cannot stop all area entries. About 1/3 of the MA area events are flights that start inside an area.

## 6. Figure

`figures/route_planner_sa_seed11.png` (pending, `tools/plot_route.py`): the real areas, the grown areas, all free
graph edges, the Dijkstra path and the route point at two decisions of SA scenario seed 11 (policy only).
