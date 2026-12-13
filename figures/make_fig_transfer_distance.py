"""The figure of the zero-shot transfer: error against the Weisfeiler-Lehman distance to the training pool.

One point per complex, the mean of three seeds, with the spread over seeds as a bar.  Complexes inside the
size range of the training pool are drawn filled, those below it open, because for them the distance and the
difficulty of the task pull in opposite directions.  The inset holds the twelve inside the range.

    python3 make_fig_transfer_distance.py transfer_distance.json fig_s_transfer_distance.pdf
"""
import json, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "transfer_distance.json"
dst = sys.argv[2] if len(sys.argv) > 2 else "fig_s_transfer_distance.pdf"
D = json.load(open(src))
C = D["complexes"]
pool = D.get("pool_subunits") or [6, 14]
lo, hi = min(pool), max(pool)
names = sorted(C)

inr = [k for k in names if lo <= C[k]["chains"] <= hi]
out = [k for k in names if k not in inr]
grab = lambda ks, f: np.array([C[k][f] for k in ks], dtype=float)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
for ks, style in ((out, dict(mfc="white", mec="0.35", label="below the pool's size range")),
                  (inr, dict(mfc="0.15", mec="0.15", label="inside the pool's size range"))):
    if not ks:
        continue
    x = grab(ks, "nearest_distance")
    y = grab(ks, "mean_tv")
    err = np.array([[C[k]["mean_tv"] - min(C[k]["tv"]), max(C[k]["tv"]) - C[k]["mean_tv"]] for k in ks]).T
    ax.errorbar(x, y, yerr=err, fmt="o", ms=5.5, mfc=style["mfc"], mec=style["mec"], ecolor="0.6",
                elinewidth=0.8, capsize=2, lw=0, label=style["label"])
ax.set_xlabel("WL distance to the nearest training network")
ax.set_ylabel("mean total variation from the\nexact split probabilities")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.set_title("(a) all 25 complexes", fontsize=9, loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(bottom=-0.002)

x = grab(inr, "nearest_distance")
y = grab(inr, "mean_tv")
err = np.array([[C[k]["mean_tv"] - min(C[k]["tv"]), max(C[k]["tv"]) - C[k]["mean_tv"]] for k in inr]).T
bx.errorbar(x, y, yerr=err, fmt="o", ms=5.5, mfc="0.15", mec="0.15", ecolor="0.6", elinewidth=0.8,
            capsize=2, lw=0)
b, a = np.polyfit(x, y, 1)
xs = np.linspace(x.min(), x.max(), 10)
bx.plot(xs, b * xs + a, "-", color="0.6", lw=0.9)
for k in inr:
    if C[k]["chains"] >= 7:
        bx.annotate("%s (%d)" % (k, C[k]["chains"]), (C[k]["nearest_distance"], C[k]["mean_tv"]),
                    textcoords="offset points", xytext=(6, -3), fontsize=7, color="0.25")
bx.set_xlabel("WL distance to the nearest training network")
bx.set_title("(b) the 12 inside the pool's size range", fontsize=9, loc="left")
bx.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(dst, bbox_inches="tight")
print("wrote", dst, "with", len(names), "complexes,", len(inr), "inside the size range")
