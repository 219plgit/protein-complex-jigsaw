"""Buried surface and atom pairs within 12 A measure the same thing (Spearman 0.99).  Where they differ, is the difference one between
interfaces that close early and interfaces that close late?

Closing step of an interface as in early_interfaces_test.py.  Within each of the 25 complexes with reported subcomplexes:
(1) Depth of an interface at a distance r: atom pairs within r per A^2 of buried surface.  Early interfaces (closing step below the
    largest of the complex) against late ones (the largest step): median depth of each group, number of complexes where the early group
    is deeper, sign test; for r = 4 ... 24 A.
(2) Pairs of interfaces with different closing steps that the two measures put in opposite order: how often each measure puts the
    earlier interface first.  For r = 12 A and the other distances.
(3) The same pairs, split by the size of the smaller interface (below and above 500 A^2 of buried surface).
(4) What the interfaces promoted by the 12 A count have in common: number of residues in contact, least compact chain.

  python3 early_late_distance_test.py   ->  early_late_distance_test.json, early_late_distance_test.txt"""
import sys, os, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman, sign
PF = json.load(open(os.path.join(HERE, "distance_profile_features.json"))); R = ("4", "5", "6", "8", "10", "12", "14", "16", "20", "24")
ind = set(json.load(open(os.path.join(HERE, "independent_networks.json")))); P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x["pairs"] for x in PF[p]}
    for x in W.cases[p]["I"]: x["pairs"] = f[frozenset((x["a"], x["b"]))]
L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}
out("(1) depth = atom pairs within r per A^2 of buried surface; early = closing step below the largest of the complex")
out(f"{'r (A)':>6s} {'early deeper':>13s} {'late deeper':>12s} {'sign test p':>12s} {'median early/late':>18s}"); res["depth"] = {}
for r in R:
    e = l = 0; ratios = []
    for p in P:
        I = W.cases[p]["I"]; top = max(x["step"] for x in I); A = [x["pairs"][r] / x["s"] for x in I if x["step"] < top]; Bl = [x["pairs"][r] / x["s"] for x in I if x["step"] == top]
        if not A or not Bl: continue
        a, b = st.median(A), st.median(Bl); e += a > b; l += a < b
        if b > 0: ratios.append(a / b)
    res["depth"][r] = dict(early_deeper=e, late_deeper=l, sign_test_two_sided_p=sign(e, l), median_ratio=st.median(ratios)); out(f"{r:>6s} {e:13d} {l:12d} {sign(e, l):12.4f} {st.median(ratios):18.2f}")
def discordant(r, grp, cond=lambda x, y: True):
    ps = bs = n = 0; prom = []
    for p in grp:
        I = W.cases[p]["I"]
        for i in range(len(I)):
            for j in range(i + 1, len(I)):
                x, y = I[i], I[j]
                if x["step"] == y["step"] or not cond(x, y): continue
                ds = x["s"] - y["s"]; dp = x["pairs"][r] - y["pairs"][r]
                if ds * dp >= 0: continue
                early = x if x["step"] < y["step"] else y; n += 1
                if (early is x) == (dp > 0): ps += 1; prom.append((p, early, y if early is x else x))
                else: bs += 1
    return n, ps, bs, prom
out("\n(2) pairs of interfaces with different closing steps that buried surface and the pair count put in opposite order")
out(f"{'r (A)':>6s} {'pairs':>6s} {'count right':>12s} {'surface right':>14s} {'sign test p':>12s}    21 complexes   4 complexes"); res["discordant"] = {}
for r in R:
    n, ps, bs, _ = discordant(r, P); a = discordant(r, [p for p in P if p not in ind]); b = discordant(r, [p for p in P if p in ind])
    res["discordant"][r] = dict(pairs=n, count_right=ps, surface_right=bs, sign_test_two_sided_p=sign(ps, bs), set21=a[:3], set4=b[:3]); out(f"{r:>6s} {n:6d} {ps:12d} {bs:14d} {sign(ps, bs):12.4f}    {a[1]:3d} / {a[2]:3d}      {b[1]:3d} / {b[2]:3d}")
out("\n(3) the same at 12 A, by the buried surface of the smaller interface of the pair"); res["by size"] = {}
for label, cond in (("below 500 A^2", lambda x, y: min(x["s"], y["s"]) < 500), ("500 A^2 and above", lambda x, y: min(x["s"], y["s"]) >= 500)):
    n, ps, bs, _ = discordant("12", P, cond); res["by size"][label] = dict(pairs=n, count_right=ps, surface_right=bs, sign_test_two_sided_p=sign(ps, bs)); out(f"  {label:20s} pairs {n:3d}   count right {ps:3d}   surface right {bs:3d}   p {sign(ps, bs):.4f}")
n, ps, bs, prom = discordant("12", P); per = {}
for p, e, l in prom: per[p] = per.get(p, 0) + 1
out("\n(4) pairs where the 12 A count is right and buried surface is not, by complex: " + ", ".join(f"{k} {v}" for k, v in sorted(per.items(), key=lambda t: -t[1])))
comp = [(e["least compact chain"], l["least compact chain"]) for _, e, l in prom]; out(f"    early interface has the less compact chain in {sum(a > b for a, b in comp)} of {len(comp)}, the more compact in {sum(a < b for a, b in comp)}")
dens = [(e["pairs"]["4"] / e["s"], l["pairs"]["4"] / l["s"]) for _, e, l in prom]; out(f"    early interface has more pairs within 4 A per A^2 in {sum(a > b for a, b in dens)} of {len(dens)}")
gap = [abs(e["s"] - l["s"]) / max(e["s"], l["s"]) for _, e, l in prom]; out(f"    median difference of buried surface within these pairs: {100 * st.median(gap):.0f}% of the larger")
res["promoted"] = dict(per_complex=per, median_relative_surface_gap=st.median(gap))
json.dump(res, open(os.path.join(HERE, "early_late_distance_test.json"), "w"), indent=1); open(os.path.join(HERE, "early_late_distance_test.txt"), "w").write("\n".join(L) + "\n")
out("\n(5) by complex (each complex counted once, for the measure right in more of its pairs)"); res["by complex"] = {}
for r in R:
    cw = sw = 0
    for p in P:
        n, ps, bs, _ = discordant(r, [p]); cw += ps > bs; sw += bs > ps
    res["by complex"][r] = dict(count=cw, surface=sw, sign_test_two_sided_p=sign(cw, sw)); out(f"{r:>6s} A   count {cw:2d}   surface {sw:2d}   p {sign(cw, sw):.4f}")
out("\npairs at 12 A (complex: early interface, surface, pairs, step | late interface, surface, pairs, step)")
for p, e, l in prom: out(f"  {p}: {e['a']}-{e['b']} {e['s']:.0f} {e['pairs']['12']} step {e['step']} | {l['a']}-{l['b']} {l['s']:.0f} {l['pairs']['12']} step {l['step']}")
json.dump(res, open(os.path.join(HERE, "early_late_distance_test.json"), "w"), indent=1); open(os.path.join(HERE, "early_late_distance_test.txt"), "w").write("\n".join(L) + "\n")
