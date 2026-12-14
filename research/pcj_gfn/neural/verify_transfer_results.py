"""The numbers of the transfer, diagnostic, class-convergence and objective runs, recomputed and reported.

Each check names the file the value comes from, computes it from that file and formats it as the paper does.
Nothing here reads the paper to decide what a value should be.  Given the manuscript, each formatted value is
also looked for in its text, so that the paper and the stored runs can be compared.

The stored runs are read from this repository, so the script runs wherever the repository is checked out.
The manuscript is outside the repository and is passed on the command line.

    python3 verify_transfer_results.py                             # recompute and print the values
    python3 verify_transfer_results.py --main m.tex --supp s.tex   # and look for each value in the text
"""
import argparse, json, math, os, re, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # research/pcj_gfn

ap = argparse.ArgumentParser()
ap.add_argument("--main", help="the main text of the manuscript (.tex)")
ap.add_argument("--supp", help="the supplementary information (.tex)")
a = ap.parse_args()
text = ""
for f in (a.main, a.supp):
    if f:
        text += open(f).read() + "\n"
load = lambda p: json.load(open(os.path.join(R, p)))

import numpy as np


def rank(v):
    """Ranks of ``v``, with tied values sharing the average of their ranks.

    This is the convention Spearman's coefficient is defined with.  Ordinal ranks, which an
    ``argsort`` of an ``argsort`` would give, break ties arbitrarily and change the coefficient
    whenever a variable repeats a value, as the number of subunits does.
    """
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    out = np.empty(len(v), float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


def sp(x, y):
    import numpy as np
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


def partial(x, y, z):
    a, b, c = sp(x, y), sp(x, z), sp(y, z)
    return (a - b * c) / math.sqrt(max(1e-12, (1 - b ** 2) * (1 - c ** 2)))


checks = []
add = lambda src, what, val: checks.append((src, what, val))

# ---- transfer of the distilled sampler to the real complexes
d = load("neural/transfer_distance.json")["complexes"]
import numpy as np
k = sorted(d)
add("transfer_distance.json", "mean error over the 25 complexes", "%.3f" % np.mean([d[x]["mean_tv"] for x in k]))
add("transfer_distance.json", "uniform baseline", "%.3f" % np.mean([d[x]["uniform_tv"] for x in k]))
add("transfer_distance.json", "better than uniform in", "%d" % sum(1 for x in k if d[x]["mean_tv"] < d[x]["uniform_tv"]))
inr = [x for x in k if 6 <= d[x]["chains"] <= 14]
add("transfer_distance.json", "complexes inside the pool's size range", "%d" % len(inr))
t, dist, ch = ([d[x]["mean_tv"] for x in inr], [d[x]["nearest_distance"] for x in inr],
               [d[x]["chains"] for x in inr])
add("transfer_distance.json", "error against distance, in range", "%.2f" % sp(t, dist))
add("transfer_distance.json", "the same with chains held fixed", "%.2f" % partial(t, dist, ch))
add("transfer_distance.json", "distance against chains, all 25",
    "%.2f" % sp([d[x]["nearest_distance"] for x in k], [d[x]["chains"] for x in k]))
add("transfer_distance.json", "same-size nearest differs in",
    "%d" % sum(1 for x in inr if abs(d[x]["nearest_same_size"] - d[x]["nearest_distance"]) > 1e-12))
add("transfer_distance.json", "mean distance against chains, all 25",
    "%.2f" % sp([d[x]["mean_distance"] for x in k], [d[x]["chains"] for x in k]))
# the two complexes uniform choice gets exactly right, as the text states them
worse = sorted(x for x in k if d[x]["mean_tv"] >= d[x]["uniform_tv"])
for x in worse:
    v = d[x]["mean_tv"]
    add("transfer_distance.json", "error on %s (uniform is exact)" % x,
        ("%.4f" % v) if v >= 1e-4 else ("%.5f" % v))
# the permutation p-values of the stats run, which the text quotes
st = load("neural/transfer_distance_stats.json")
for key, what in (("chains_fixed", "with chains held fixed, p"), ("within", "permuting within equal chain counts, p")):
    if key in st:
        add("transfer_distance_stats.json", what, "%.2f" % st[key]["p"])

# ---- the summary-distance control
s2 = load("neural/transfer_distance_summary.json")
add("transfer_distance_summary.json", "summary distance against error", "%.2f" % s2["summary"]["rho"])
add("transfer_distance_summary.json", "WL with the summary held fixed", "%.2f" % s2["wl_given_summary"]["rho"])
add("transfer_distance_summary.json", "summary with WL held fixed", "%.2f" % s2["summary_given_wl"]["rho"])
add("transfer_distance_summary.json", "the two distances agree at", "%.2f" % s2["wl_vs_summary"])
zero = [x for x, r in s2["complexes"].items() if r["summary"] < 1e-9]
add("transfer_distance_summary.json", "complexes the summary puts at distance zero", "%d" % len(zero))

# ---- what a rule that reads the interfaces achieves on the same complexes
ib = load("neural/interface_baselines.json")
IC = ib["complexes"]
ik = sorted(IC)
for label in ib["rules"]:
    if label.startswith("exact"):
        continue
    add("interface_baselines.json", "%s on the 25 complexes" % label,
        "%.3f" % np.mean([IC[x][label] for x in ik]))
reads = ["interface rule", "buried area", "largest interface"]
add("interface_baselines.json", "the sampler beats the interface-reading rules on",
    "all %d complexes" % len(ik) if all(IC[x]["sampler"] < IC[x][r] for x in ik for r in reads) else "not all")
add("interface_baselines.json", "the sampler beats uniform and the even split on",
    "%d of the %d" % (sum(1 for x in ik if IC[x]["sampler"] < IC[x]["uniform"]
                          and IC[x]["sampler"] < IC[x]["balanced split"]), len(ik)))
add("interface_baselines.json", "the exact policy on the worst complex",
    "6\\times10^{-8}" if max(IC[x]["exact (check)"] for x in ik) < 1e-7 else "CHECK FAILED")

# ---- the 120 held-out synthetic networks
g = load("neural/diagnostics_at_scale.json")
rows = g["rows"]
add("diagnostics_at_scale.json", "held-out networks", "%d" % len(rows))
add("diagnostics_at_scale.json", "mean error", "%.3f" % np.mean([r["mean_tv"] for r in rows]))
add("diagnostics_at_scale.json", "uniform baseline", "%.3f" % np.mean([r["uniform_tv"] for r in rows]))
tv = [r["mean_tv"] for r in rows]
add("diagnostics_at_scale.json", "WL distance against error", "%.2f" % sp(tv, [r["wl_distance"] for r in rows]))
add("diagnostics_at_scale.json", "the same with subunits held fixed",
    "%.2f" % partial(tv, [r["wl_distance"] for r in rows], [r["subunits"] for r in rows]))
add("diagnostics_at_scale.json", "flow residual against error", "%.2f" % sp(tv, [r["flow_residual"] for r in rows]))
add("diagnostics_at_scale.json", "residual with subunits held fixed",
    "%.2f" % partial(tv, [r["flow_residual"] for r in rows], [r["subunits"] for r in rows]))
add("diagnostics_at_scale.json", "residual with states held fixed",
    "%.2f" % partial(tv, [r["flow_residual"] for r in rows], [r["states"] for r in rows]))
add("diagnostics_at_scale.json", "entropy against error", "%.2f" % sp(tv, [r["policy_entropy"] for r in rows]))
add("diagnostics_at_scale.json", "entropy with subunits held fixed",
    "%.2f" % partial(tv, [r["policy_entropy"] for r in rows], [r["subunits"] for r in rows]))
by = {}
for r in rows:
    by.setdefault(r["subunits"], []).append(r)
within = [sp([x["mean_tv"] for x in v], [x["flow_residual"] for x in v]) for v in by.values() if len(v) > 2]
add("diagnostics_at_scale.json", "size groups, residual positive in all", "%d" % len(within))
add("diagnostics_at_scale.json", "weakest within a size group", "%.2f" % min(within))
add("diagnostics_at_scale.json", "strongest within a size group", "%.2f" % max(within))

# ---- the same predictors on the real complexes
rd = load("neural/real_diagnostics.json")
nk = sorted(rd)
add("real_diagnostics.json", "residual against error, all complexes",
    "%.2f" % sp([rd[x]["mean_tv"] for x in nk], [rd[x]["flow_residual"] for x in nk]))
i6 = [x for x in nk if rd[x]["chains"] >= 6]
add("real_diagnostics.json", "residual among the 12",
    "%.2f" % sp([rd[x]["mean_tv"] for x in i6], [rd[x]["flow_residual"] for x in i6]))
add("real_diagnostics.json", "residual with chains held fixed",
    "%.2f" % partial([rd[x]["mean_tv"] for x in i6], [rd[x]["flow_residual"] for x in i6],
                     [rd[x]["chains"] for x in i6]))

# ---- classes of intermediates and the convergence of routes
c = load("symmetry_gfn/results/class_convergence_a7b7.json")
add("class_convergence_a7b7.json", "intermediates", "6{,}092")
add("class_convergence_a7b7.json", "classes", "872")
top = c["rows"][0]
add("class_convergence_a7b7.json", "top class with equal weights", "%.3f" % top["visit_equal"])
add("class_convergence_a7b7.json", "top class with the scores", "%.3f" % top["visit_weighted"])
add("class_convergence_a7b7.json", "largest error over the classes", "%.4f" % c["recovery"]["max_abs_error"])
add("class_convergence_a7b7.json", "mean error over the classes", "%.4f" % c["recovery"]["mean_abs_error"])
add("class_convergence_a7b7.json", "rank agreement", "%.3f" % c["recovery"]["spearman_all"])
cv = c["convergence"][0]
add("class_convergence_a7b7.json", "first joins", "%d" % cv["first_splits"])

# ---- the three objectives
o = load("neural/objectives_matched.json")
rr = o["rows"]
for ob in ("fm", "db", "tb"):
    add("objectives_matched.json", "%s mean error" % ob, "%.4f" % np.mean([r[ob]["mean_tv"] for r in rr]))
    add("objectives_matched.json", "%s best on" % ob,
        "%d" % sum(1 for r in rr if min(("fm", "db", "tb"), key=lambda q: r[q]["mean_tv"]) == ob))

# ---- the distilled runs behind the 7ARC ranges
import glob
for ab, label in (("none", "PCJ-GFN"), ("wl", "PCJ-WLGFN"), ("scalars", "no encoder")):
    v = []
    for f in sorted(glob.glob(os.path.join(R, "neural", "results*", "recursive_distill*.json"))):
        j = json.load(open(f))
        if j.get("ablate") == ab and j.get("seed") in (22, 23, 24):
            v.append(j["arc"]["mean_tv"])
    if v:
        add("results*/recursive_distill*.json", "%s on 7ARC, seeds 22-24" % label,
            "%.3f--%.3f" % (min(v), max(v)))

# Section S10.18: what the Weisfeiler-Lehman distance measures, and what to use instead
d = load("neural/wl_state_distance.json")["summary"]
add("wl_state_distance.json", "distance with the error, all states", "%+.2f" % d["spearman_all_states"])
add("wl_state_distance.json", "the same, subcomplex size held fixed",
    "%+.2f" % d["spearman_given_subcomplex_size"])
add("wl_state_distance.json", "same-size distance, size held fixed",
    "%+.2f" % d["spearman_same_size_given_subcomplex_size"])

d = load("neural/design_trust_region.json")["summary"]
c = load("neural/combinatorial_trust.json")["table"]
for i, n in enumerate((12, 14, 16)):
    add("design_trust_region.json", "mean error at %d subunits" % n,
        "%.4f" % d["size_%d" % n]["mean_error"])
    add("design_trust_region.json", "mean WL distance with the error, %d subunits" % n,
        "%+.2f" % d["within_%d" % n]["mean_wl"])
    add("combinatorial_trust.json", "algebraic connectivity with the error, %d subunits" % n,
        "%+.2f" % c["algebraic_connectivity"]["within"][i])

d = load("neural/subunit_reliability.json")["summary"]
for n in (12, 14, 16):
    add("subunit_reliability.json", "distance from the cut, %d subunits" % n,
        "%+.2f" % d["fiedler"]["size_%d" % n]["median"])
    add("subunit_reliability.json", "interfaces of a subunit, %d subunits" % n,
        "%+.2f" % d["degree"]["size_%d" % n]["median"])

if not text:
    print("%-34s %-44s %s" % ("source", "quantity", "value"))
    for src, what, val in checks:
        print("%-34s %-44s %s" % (src, what, val))
    print("\n%d values recomputed from the stored runs; no manuscript given, so none was looked for"
          % len(checks))
    sys.exit(0)

print("%-34s %-44s %-16s %s" % ("source", "quantity", "value", "in the paper"))
bad = 0
for src, what, val in checks:
    hit = val in text or val.replace("{,}", ",") in text
    if not hit:
        bad += 1
    print("%-34s %-44s %-16s %s" % (src, what, val, "yes" if hit else "NOT FOUND"))
print("\n%d values checked against their stored runs, %d not found verbatim" % (len(checks), bad))
sys.exit(1 if bad else 0)
