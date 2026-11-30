# Report material (branch `report`, 2026-11-29)

| File | Content |
|---|---|
| `SUMMARY.md` | Final designs, MA path to 0 intrusions, hindsight analysis, rejected options, SA choice, JEPA study, branching data, pitfalls |
| `THREE_SEED_TABLES.md` | Seeds 7 / 11 / 42 for all main sets (policy alone, shields, previous and final sets, JEPA) |
| `MA_LEVERS_NEGATIVE.md` | Escape-heading check, weaker rescue, speed floor: all fail (negative results) |
| `GOAL_RESCUE.md` | MA goal rescue: tuning 13 / 17, choice 7 / 11, seed 42; paired tables |
| `LEADERBOARD.md` | Placement under the board ranking and under the user rank order |
| `RESULTS_TABLE.md` | Running log of all result tables with job IDs |
| `ROUTE_PLANNER.md` | Route planner: visibility graph + Dijkstra, how the policy uses it, guards, limits |
| `figures/` | Videos (GIF) and track PNGs: shield on / off for SA and MA, training stages; training curves (see `figures/README.md`) |
| `data/` | `goal_rescue.csv` (summary numbers), board snapshot JSON |
| `analysis/` | MA hindsight events (seeds 13 / 17) |
| `agent_notes/` | Handoffs, SA state, pre-registered seed-42 choice, MA bug-fix result (`MA_BUGFIX_SIMPLIFY_2026-11-30.md`) |
| `tools/` | Scripts that build the tables (need the result JSON files on DAIC) |

Final code: branch `final-sa` (`FINAL_SA.md`) and branch `final-ma` (`bluesky_rl_transformer/FINAL_MA.md`).
