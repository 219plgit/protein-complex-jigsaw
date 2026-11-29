"""Figure for Supplementary Section S10: learned log F against exact log Z on 7ARC (from learned_values.npz)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load("learned_values.npz"); z, k = d["z"], d["k"]
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
a = ax[0]; f = d["recursive_flow_22"]; a.plot([0, 32], [0, 32], color="black", lw=0.6); a.scatter(z, f, s=1.2, color="black", linewidths=0, rasterized=True)
a.set_xlabel("exact log Z of the subcomplex"); a.set_ylabel("learned log F (PCJ-GFN, flow-trained)"); a.set_xlim(0, 32); a.set_ylim(0, 32); a.set_title("a  30,830 subcomplexes of 7ARC", loc="left", fontsize=9)
a = ax[1]; sizes = np.arange(2, 17)
def med(tags): return [np.median([np.abs(d[t][k == s] - z[k == s]).mean() for t in tags]) for s in sizes]
a.plot(sizes, med([f"recursive_flow_{s}" for s in range(19, 25)]), color="black", lw=1.4, ls="-", marker="o", ms=3, label="flow-trained (6 seeds, median)")
a.plot(sizes, med(["recursive_flow_scalars_22"]), color="black", lw=1.0, ls=":", marker="s", ms=3, mfc="white", label="flow-trained, no graph encoder")
a.plot(sizes, med([f"recursive_distill_{s}" for s in range(19, 25)]), color="black", lw=1.0, ls="--", marker="^", ms=3, mfc="white", label="distilled (6 seeds, median)")
a.set_xlabel("subunits in the subcomplex"); a.set_ylabel("mean |learned − exact| (nats)"); a.set_ylim(0, None); a.legend(frameon=False, fontsize=8); a.set_title("b  error by size", loc="left", fontsize=9)
for a in ax: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig("fig_s12_learned_values.pdf", dpi=300); fig.savefig("fig_s12_learned_values.png", dpi=110)
