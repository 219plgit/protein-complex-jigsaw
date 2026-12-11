"""Does fractality matter, once the distances between atoms are known?

A set of points is fractal over a range of distances when the number of pairs within r grows as a power of r; the exponent is its
(correlation) dimension.  Here the pairs are those between the atoms of the two chains of an interface (distance_profile_features.json),
and those among the atoms of the interface region (correlation_dimension of distance_features.json).
(1) Is there a power law?  For every interface, the straight-line fit of log(pairs within r) on log r over 4-24 A (R^2), and the local
    exponent between successive distances: constant if the growth is a power law.
(2) Do the exponents go with closing early?  The exponent over 4-8, 6-16 and 12-24 A and the correlation dimension of the region, as
    they are and beyond size, in the 25 complexes with reported subcomplexes (as in early_interfaces_test.py).
(3) Do they add to the score weighted by importance, each complex left out?

  python3 fractal_distance_test.py   ->  fractal_distance_test.json, fractal_distance_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
DP = json.load(open(os.path.join(HERE, "distance_profile_features.json"))); DF = json.load(open(os.path.join(HERE, "distance_features.json"))); R = (4, 5, 6, 8, 10, 12, 14, 16, 20, 24)
def fit(p, rs):
    x = [math.log(r) for r in rs]; y = [math.log(max(p[str(r)], 1)) for r in rs]; n = len(x); mx = sum(x) / n; my = sum(y) / n; sxx = sum((a - mx) ** 2 for a in x); sxy = sum((a - mx) * (b - my) for a, b in zip(x, y)); syy = sum((b - my) ** 2 for b in y)
    return sxy / sxx, (sxy * sxy / (sxx * syy) if syy > 0 else 1.0)
EXP = {"exponent 4-8 A": (4, 5, 6, 8), "exponent 6-16 A": (6, 8, 10, 12, 14, 16), "exponent 12-24 A": (12, 14, 16, 20, 24)}
for p, c in W.cases.items():
    g = {frozenset((x["a"], x["b"])): x["pairs"] for x in DP[p]}; h = {frozenset((x["a"], x["b"])): x for x in DF[p]}
    for x in c["I"]:
        q = g[frozenset((x["a"], x["b"]))]; x["_p"] = q
        for k, rs in EXP.items(): x[k] = fit(q, rs)[0]
        x["correlation dimension"] = h[frozenset((x["a"], x["b"]))]["correlation_dimension"]

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; P = list(W.cases); allr = [x for p in P for x in W.cases[p]["I"]]
    r2 = sorted(fit(x["_p"], R)[1] for x in allr); loc = [[math.log(x["_p"][str(b)] / max(x["_p"][str(a)], 1)) / math.log(b / a) for x in allr if x["_p"][str(a)] > 0] for a, b in zip(R, R[1:])]; med = lambda v: sorted(v)[len(v) // 2]
    res["power law"] = dict(median_R2=med(r2), lowest_R2=r2[0], local_exponent_median={f"{a}-{b}": med(v) for (a, b), v in zip(zip(R, R[1:]), loc)})
    out(f"(1) straight line of log pairs on log r, 4-24 A: median R^2 {med(r2):.3f}, lowest {r2[0]:.3f}"); out("    local exponent, median over the interfaces: " + ", ".join(f"{a}-{b} A {med(v):.2f}" for (a, b), v in zip(zip(R, R[1:]), loc)))
    lx = [math.log(x["s"]) for x in allr]; mx = sum(lx) / len(lx); out(f"\n(2) {'measure':34s} {'early':>6s} {'late':>5s} {'p':>8s} {'median':>7s} {'with size':>10s}"); res["single interfaces"] = {}; KEYS = list(EXP) + ["correlation dimension"]
    for k in KEYS:
        y = [x[k] for x in allr]; my = sum(y) / len(y); b1 = sum((u - mx) * (v - my) for u, v in zip(lx, y)) / sum((u - mx) ** 2 for u in lx); b0 = my - b1 * mx
        for x in allr: x[k + ", beyond size"] = x[k] - (b0 + b1 * math.log(x["s"]))
        for label in (k, k + ", beyond size"):
            rs = [c for c in (spearman([x[label] for x in W.cases[p]["I"]], [x["step"] for x in W.cases[p]["I"]]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort(); ws = spearman([x[label] for x in allr], [x["s"] for x in allr])
            res["single interfaces"][label] = dict(early=neg, late=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=rs[len(rs) // 2], spearman_with_buried_surface=ws); out(f"    {label:34s} {neg:6d} {pos:5d} {sign(neg, pos):8.4f} {rs[len(rs) // 2]:7.2f} {ws:10.2f}")
    def loo(desc):
        keep = W.DESC; W.DESC = desc; t = {m: 0.0 for m in W.METHODS}
        for p in P:
            c = W.cases[p]; line, imp = W.learn([q for q in P if q != p]); E = W.scored(c["I"], line, imp)
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m] += sum(c["score"](tr) for tr in ts) / len(ts)
        W.DESC = keep; return t
    base = W.DESC; out(f"\n(3) score weighted by importance, each complex left out, of 66 {'':22s}" + "".join(f"{m:>22s}" for m in W.METHODS)); res["weighted, left out"] = {}
    for label, desc in [("size and the five earlier descriptors", base)] + [("with " + k, base + (k,)) for k in KEYS] + [("with the four exponents", base + tuple(KEYS))]:
        t = loo(desc); res["weighted, left out"][label] = t; out(f"    {label:58s}" + "".join(f"{t[m]:>22.1f}" for m in W.METHODS))
    json.dump(res, open(os.path.join(HERE, "fractal_distance_test.json"), "w"), indent=1); open(os.path.join(HERE, "fractal_distance_test.txt"), "w").write("\n".join(L) + "\n")
