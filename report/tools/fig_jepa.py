"""Figure: how SAPT (Shield-Aware Predictive Training; JEPA arm shtfcf) works (report, 2026-11-30). One model only (user: the best JEPA arm;
shtfcf has the best MA result without the shield and needs the shield least).

Style of report/tools/fig_observation.py (council): matplotlib only, no legend and no long text in the image
(the caption explains all symbols), same token colours and order as obs_egocentric, JEPA parts #17becf,
training-only parts dashed. Output: report/figures/jepa_method.png (dpi 200) + .pdf + .json.
Facts (checkpoint args of runs/jepa_shtfcf/models/jepa_shtfcf.pt; scripts/train.py of snapshot j6):
  60 input tokens (route_token 0: the route point is in the goal token), encoder 3 layers / width 128 / 4 heads,
  heads read encoder token outputs + executed action, horizons k = 1, 3, counterfactual weights 1 (intrusion cost) and 10 (trap),
  gradient into the encoder 0.2 of the PPO gradient norm, shadow shield cost 1 x angle/90 deg + 0.5 per fallback,
  free-heading share over 9 test headings, Lagrangian cost critics (MA: area 0.02, intrusion 0.005).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "figures"
C = dict(read="#dddddd", own="#1f77b4", lidar="#888888", ac="#e67e22", area="#c0392b", goal="#e91e9c",
         act="#2ca02c", edge="#6c3483", jepa="#17becf", shield="#7f7f7f", enc="#f0f0f0")
GROUPS = [("read", 1, "1"), ("own", 1, "2"), ("lidar", 30, "3  lidar (30)"), ("ac", 10, "4  aircraft (10)"),
          ("area", 5, "5  areas (5)"), ("goal", 1, "6"), ("act", 4, "7\nactions (4)"), ("edge", 8, "8  sector edge (8)")]
GAP = 1.6

fig = plt.figure(figsize=(13.5, 6.0))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.93])
ax.set_xlim(0, 100); ax.set_ylim(0, 55); ax.axis("off")
ax.set_title("Shield-Aware Predictive Training (SAPT), MA: network and training signals", fontsize=11, loc="left")

# token rows: input (y0) and encoder output (y1); x from 3 to ~75
W = 0.9; total = sum(n for _, n, _ in GROUPS) + GAP * (len(GROUPS) - 1)
sx = 70.0 / total; x0 = 3.0
pos = {}


def token_row(y, alpha, labels):
    x = x0
    for key, n, lab in GROUPS:
        xs = x
        for i in range(n):
            hatch = "////" if key in ("ac", "area") and i >= n - 2 else None   # empty slots: masked
            ax.add_patch(Rectangle((x, y), W * sx, 2.2, facecolor="white" if hatch else C[key], hatch=hatch,
                                   edgecolor="black", lw=0.5, alpha=alpha))
            x += sx
        pos[key] = (xs, x - sx + W * sx)
        if labels:
            ax.text((xs + x - sx + W * sx) / 2, y - 1.4, lab, ha="center", va="top", fontsize=9, weight="bold")
        x += GAP * sx


token_row(4.0, 0.85, True)
ax.text(1.5, 5.1, "$o_t$", ha="right", va="center", fontsize=11)
enc = FancyBboxPatch((x0, 10.5), 70.0, 7.0, boxstyle="round,pad=0.3", facecolor=C["enc"], edgecolor="black", lw=1)
ax.add_patch(enc)
ax.text(x0 + 35, 14.0, "Transformer encoder  (3 layers, width 128, 4 heads)", ha="center", va="center", fontsize=11)
ax.annotate("", (x0 + 35, 10.2), (x0 + 35, 6.4), arrowprops=dict(arrowstyle="->", lw=1.2))
token_row(20.5, 0.55, False)
ax.text(1.5, 21.6, "$h_t$", ha="right", va="center", fontsize=11)
ax.annotate("", (x0 + 35, 20.3), (x0 + 35, 17.9), arrowprops=dict(arrowstyle="->", lw=1.2))


def box(x, y, w, h, text, color, dashed=False, fc="white", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25", facecolor=fc, edgecolor=color,
                                lw=1.4, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def arrow(p, q, color="black", dashed=False, lw=1.1, text=None, toff=(0, 0), rad=0.0):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls="--" if dashed else "-",
                                          connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, fontsize=9, color=color,
                ha="center", va="center")


rd = sum(pos["read"]) / 2; ow = sum(pos["own"]) / 2; acx = sum(pos["ac"]) / 2
# actor and critics
box(1.0, 30.0, 15.0, 5.0, "actor MLP (64, 64)\nheading offset, speed", "black")
box(17.5, 30.0, 15.0, 5.0, "attention critic\nvalue", "black", dashed=True)
box(34.0, 30.0, 15.0, 5.0, "cost critics\n(area, intrusion)", "black", dashed=True)
arrow((rd, 23.0), (8.5, 29.6)); arrow((rd + 1, 23.0), (25.0, 29.6), dashed=True)
arrow((rd + 2, 23.0), (41.5, 29.6), dashed=True)
ax.text(10.5, 36.3, "$a_t$", ha="center", fontsize=11)
# prediction heads: read h_t rows + the executed action a_t
J = C["jepa"]
box(52.0, 29.0, 20.0, 6.0, "feature head\n$\\Delta$ 8 row values of aircraft $j$, $t{+}k$", J, dashed=True)
box(52.0, 38.5, 20.0, 6.0, "trap head\n$\\Delta$ free-heading share, $t{+}k$", J, dashed=True)
arrow((acx, 23.0), (60.0, 28.6), color=J, dashed=True)
arrow((ow, 23.0), (51.6, 41.5), color=J, dashed=True, rad=-0.25)
ax.text(63.0, 25.0, "+ $a_t$", color=J, fontsize=10)
# targets
arrow((80.0, 32.0), (72.4, 32.0), color=J, dashed=True, text="target", toff=(1.0, 1.2))
ax.text(80.5, 32.0, "aircraft rows of $o_{t+k}$", va="center", fontsize=9)
box(78.0, 38.0, 19.0, 7.0, "shadow shield\n(computes, does not act)\ncost: angle / 90° + 0.5 per fallback", C["shield"], fc="#f4f4f4", fs=8.8)
arrow((77.7, 41.5), (72.4, 41.5), color=C["shield"], text="target", toff=(1.0, 1.2))
ax.plot([8.5, 8.5, 99.3, 99.3], [37.8, 53.0, 53.0, 41.5], color=C["shield"], lw=1.1)
arrow((99.3, 41.5), (97.5, 41.5), color=C["shield"])
ax.text(30.0, 53.7, "$a_t$ (flies unchanged)", fontsize=9, color=C["shield"], ha="center")
# counterfactual terms into the advantages
box(52.0, 47.3, 20.0, 3.6, "counterfactual risk $\\to$ advantages", J, dashed=True, fs=9)
arrow((62.0, 45.1), (62.0, 47.0), color=J, dashed=True)
arrow((52.3, 32.0), (52.3, 47.0), color=J, dashed=True, rad=-0.35)
# gradient into the encoder
arrow((73.4, 32.0), (73.4, 15.5), color=J, dashed=True, lw=1.8)
ax.plot([72.4, 73.4], [32.0, 32.0], color=J, lw=1.8, ls="--"); ax.plot([72.4, 73.4], [41.5, 41.5], color=J, lw=1.8, ls="--")
ax.plot([73.4, 73.4], [32.0, 41.5], color=J, lw=1.8, ls="--")
ax.text(75.5, 21.0, "gradient into the encoder:\nat most 0.2 $\\times$ PPO gradient norm", color=J, fontsize=9, va="center")

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "jepa_method.png", dpi=200)
fig.savefig(OUT / "jepa_method.pdf")
meta = dict(figure="jepa_method", model="tpioger/jepa/runs/jepa_shtfcf/models/jepa_shtfcf.pt (1M MA steps from sa_route_ft_final)",
            route_token=0, tokens=60, horizons=[1, 3], grad_ratio=0.2, cf_coef=1.0, trap_cf_coef=10.0,
            shadow_cost=dict(angle_weight=1.0, fallback=0.5), lagrangian="restricted_area_events:0.02,intrusion_events:0.005")
(OUT / "jepa_method.json").write_text(json.dumps(meta, indent=1))
print("wrote", OUT / "jepa_method.png")
