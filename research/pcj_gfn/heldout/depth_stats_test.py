"""Statistics for "interfaces that close early are slightly deeper", on the 25 complexes with reported subcomplexes.

Depth of an interface at a distance r: atom pairs within r per A^2 of buried surface (distance_profile_features.json, bsa tables).
Early = closing step below the largest of the complex; late = the largest step (early_late_distance_test.py).  For each r:
  per complex, the ratio of the median depth of the early interfaces to that of the late ones;
  over the 25 complexes: median ratio with a bootstrap 95% interval (10,000 resamples of complexes, fixed seed), number of complexes
  with a ratio above and below 1, sign test, Wilcoxon signed-rank test on the logarithm of the ratio, and the correction of the ten
  Wilcoxon p-values for ten distances (Holm);
  the Spearman correlation of depth with the closing step within each complex (negative = deeper closes earlier): median, signs;
  the same ratio for the 21 complexes of Peterson et al. and the 4 of Marsh et al. separately.

  python3 depth_stats_test.py   ->  depth_stats_test.json, depth_stats_test.txt"""
import os, sys, json, math, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import early_late_distance_test as E
from scipy.stats import wilcoxon
W, P, R, sign, spearman, ind = E.W, E.P, E.R, E.sign, E.spearman, E.ind
L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}; rng = random.Random(1); rows = []
out(f"\n{'r (A)':>6s} {'median early/late':>18s} {'95% interval':>15s} {'above 1':>8s} {'below 1':>8s} {'sign p':>8s} {'Wilcoxon p':>11s} {'Holm':>7s}   {'Spearman with step: median, neg/pos':>36s}   {'21 complexes':>13s} {'4 complexes':>12s}")
for r in R:
    ratio = {}; rs = []
    for p in P:
        I = W.cases[p]["I"]; top = max(x["step"] for x in I); A = [x["pairs"][r] / x["s"] for x in I if x["step"] < top]; B = [x["pairs"][r] / x["s"] for x in I if x["step"] == top]
        if A and B and st.median(B) > 0 and st.median(A) > 0: ratio[p] = st.median(A) / st.median(B)
        c = spearman([x["pairs"][r] / x["s"] for x in I], [x["step"] for x in I])
        if c is not None: rs.append(c)
    v = list(ratio.values()); boot = sorted(st.median(rng.choices(v, k=len(v))) for _ in range(10000)); lo, hi = boot[249], boot[9749]; up = sum(x > 1 for x in v); dn = sum(x < 1 for x in v)
    wp = float(wilcoxon([math.log(x) for x in v]).pvalue); rs.sort(); m21 = st.median(ratio[p] for p in ratio if p not in ind); m4 = st.median(ratio[p] for p in ratio if p in ind)
    rows.append(dict(r=r, complexes=len(v), median_ratio=st.median(v), interval=(lo, hi), above=up, below=dn, sign_p=sign(up, dn), wilcoxon_p=wp, spearman_median=rs[len(rs) // 2], spearman_negative=sum(c < 0 for c in rs), spearman_positive=sum(c > 0 for c in rs), median_21=m21, median_4=m4))
order = sorted(range(len(rows)), key=lambda i: rows[i]["wilcoxon_p"]); run = 0.0
for k, i in enumerate(order): run = max(run, min(1.0, (len(rows) - k) * rows[i]["wilcoxon_p"])); rows[i]["holm"] = run
for d in rows: out(f"{d['r']:>6s} {d['median_ratio']:18.3f} {d['interval'][0]:7.3f}-{d['interval'][1]:.3f} {d['above']:8d} {d['below']:8d} {d['sign_p']:8.3f} {d['wilcoxon_p']:11.3f} {d['holm']:7.2f}   {d['spearman_median']:20.2f}, {d['spearman_negative']:2d}/{d['spearman_positive']:2d}        {d['median_21']:13.3f} {d['median_4']:12.3f}")
json.dump(rows, open(os.path.join(HERE, "depth_stats_test.json"), "w"), indent=1); open(os.path.join(HERE, "depth_stats_test.txt"), "w").write("\n".join(L) + "\n")
