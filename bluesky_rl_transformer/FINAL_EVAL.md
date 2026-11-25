# Final submission settings (2026-11-25)

Model for both tracks: `models/sa_route_ft_final.pt` (trained in SA only; MA uses the same weights).
All shield flags default to off. Run from `bluesky_rl_transformer/` with `PYTHONPATH=..`.

## Single agent (full shield)

```
python -m scripts.competition_eval --model models/sa_route_ft_final.pt --env sa --seed 42 --episodes 1000 \
  --heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 \
  --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-route-km 3
```

Seed 42: clean 86.6 %, goal 99.7 %, intrusions 0.148, area 0.021, sector 0.002, flight time 1016 s.

## Multi agent (full shield + coordination rules, set "g15")

```
python -m scripts.competition_eval --model models/sa_route_ft_final.pt --env ma --seed 42 --episodes 1000 \
  --heading-mask 1 --mask-mode arc --mask-intruders 1 --mask-dist-km 9.6 --mask-fb2 1 \
  --mask-route 1 --mask-route-obs 2 --mask-route-progress 1 --mask-route-km 5 \
  --mask-pref-nm 7 --mask-pref-req 1 --mask-intent 2 --mask-area-goal 1 --mask-margin-km 0.5 \
  --mask-route-budget 0.8 --mask-route-guard 2 --mask-deadend-km 25 --mask-tight 2 \
  --mask-route-oneway-km 30 --mask-goal-slow 1 --mask-oneway-orbit 1
```

Seed 42: clean 99.04 %, goal 99.79 %, intrusions 0.0020, area 0.0076, sector 0.0003, flight time 987 s.
Seeds 7 / 11 (selection seeds): clean 98.85 / 98.93 %.

Seed 42 was never used to choose a model or a setting.
