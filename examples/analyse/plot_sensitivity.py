"""Draws the result of ``pcjigsaw-analyse ... --sensitivity --json`` (needs matplotlib).
python plot_sensitivity.py result.json figure.pdf"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

v = json.load(open(sys.argv[1]))["sensitivity"]; g = v["grid"]; n = len(g); step = g[1] - g[0]
name = lambda x: "–".join(x)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
a = ax[0]; cols = ["#1b6e53", "#d9d9d9"]
if "comparison" in v:
    c = v["comparison"]; lo = c["lower_bound_of_difference"]
    reg = [[0 if all(lo[k][j] > 0 for k in range(i + 1)) else 1 for j in range(n)] for i in range(n)]
    a.imshow(reg, origin="lower", cmap=ListedColormap(cols), vmin=0, vmax=1, extent=[-step / 2, 1 + step / 2, -step / 2, 1 + step / 2], aspect="auto")
    a.set_title(f"A  {name(c['better'])} better supported than {name(c['than'])}?", fontsize=10, loc="left")
    a.legend(handles=[Patch(color=cols[0], label="holds for every score in the range"), Patch(color=cols[1], label="open: depends on the scores")], loc="upper right", fontsize=8)
a.set_xlabel("ρ: uncertainty of computational-only interface scores"); a.set_ylabel("γ: uncertainty of experimental interface scores")
b = ax[1]; r = v["intermediates"][0]
b.fill_between(g, [row[0] for row in r["lower"]], [row[0] for row in r["upper"]], color="#d95f02", alpha=0.35, label="experimental scores uncertain (against γ)")
b.fill_between(g, r["lower"][0], r["upper"][0], color="#4575b4", alpha=0.45, label="computational-only scores uncertain (against ρ)")
b.axhline(r["support_with_scores"], color="k", lw=1); b.text(0.02, r["support_with_scores"] + 0.015, f"declared scores: {r['support_with_scores']:.2f}", fontsize=8)
b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_xlabel("uncertainty of the interface scores (fraction of the score)"); b.set_ylabel(f"support of {name(r['subunits'])}: range")
b.set_title("B  Range of one support", fontsize=10, loc="left"); b.legend(fontsize=8, loc="upper left")
for x in ax: x.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=300)
