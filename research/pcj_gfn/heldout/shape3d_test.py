"""Does the three-dimensional shape of an interface region say when the interface closes?

Measures (shape3d_features.json): planarity, rugosity, box dimension, interdigitation, packing, gap.  Hypothesis, written before the
calculation: interfaces whose two surfaces are folded into each other (high rugosity, deep interdigitation, far from a plane, densely
packed, small gap) close early, and this adds to their size.
(1) Single interfaces, as in early_interfaces_test.py: in each of the 25 complexes with reported subcomplexes, the Spearman correlation
    of each measure with the closing step, as it is and beyond size (minus the line on the logarithm of buried surface); number of
    complexes with a negative (goes with closing early) and a positive correlation, sign test, median.
(1b) Size beyond each shape measure, and one measure alone as the score of the three methods.
(2) The measures as further descriptors of the score weighted by importance (importance_weighted_test.py), each complex scored with
    importances from the other 24: reported subcomplexes recovered with the five earlier descriptors, with the shape measures alone
    beside size, and with both.

  python3 shape3d_test.py   ->  shape3d_test.json, shape3d_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
SH = json.load(open(os.path.join(HERE, "shape3d_features.json"))); SHAPE = ("planarity", "rugosity", "box_dimension", "interdigitation", "packing", "gap")
for p, c in W.cases.items():
    f = {frozenset((x["a"], x["b"])): x for x in SH[p]}
    for x in c["I"]:
        for k in SHAPE: x[k] = f[frozenset((x["a"], x["b"]))][k]

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; P = list(W.cases); allr = [x for p in P for x in W.cases[p]["I"]]; lx = [math.log(x["s"]) for x in allr]; mx = sum(lx) / len(lx)
    out(f"{len(P)} complexes, {len(allr)} interfaces.  Correlation with the closing step per complex: negative = goes with closing early")
    out(f"{'measure':30s} {'negative':>9s} {'positive':>9s} {'sign test p':>12s} {'median':>8s}   {'with size':>10s}"); res["single interfaces"] = {}
    for k in SHAPE:
        y = [x[k] for x in allr]; my = sum(y) / len(y); b1 = sum((u - mx) * (v - my) for u, v in zip(lx, y)) / sum((u - mx) ** 2 for u in lx); b0 = my - b1 * mx
        for label, val in ((k, lambda x: x[k]), (k + ", beyond size", lambda x: x[k] - (b0 + b1 * math.log(x["s"])))):
            rs = [c for c in (spearman([val(x) for x in W.cases[p]["I"]], [x["step"] for x in W.cases[p]["I"]]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort()
            ws = spearman([val(x) for x in allr], [x["s"] for x in allr]); res["single interfaces"][label] = dict(negative=neg, positive=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=rs[len(rs) // 2], spearman_with_buried_surface=ws)
            out(f"{label:30s} {neg:9d} {pos:9d} {sign(neg, pos):12.4f} {rs[len(rs) // 2]:8.2f}   {ws:10.2f}")
    # (1b) which is the primary variable: size beyond each shape measure, and the shape measures alone as the score
    out("\nsize beyond each shape measure (the logarithm of buried surface minus its line on the measure):"); res["size beyond shape"] = {}
    for k in ("rugosity", "interdigitation", "planarity"):
        X = [x[k] for x in allr]; mk = sum(X) / len(X); b1 = sum((u - mk) * (v - mx) for u, v in zip(X, lx)) / sum((u - mk) ** 2 for u in X); b0 = mx - b1 * mk; val = lambda x: math.log(x["s"]) - (b0 + b1 * x[k])
        rs = [c for c in (spearman([val(x) for x in W.cases[p]["I"]], [x["step"] for x in W.cases[p]["I"]]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort()
        res["size beyond shape"][k] = dict(negative=neg, positive=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=rs[len(rs) // 2]); out(f"{'size beyond ' + k:30s} {neg:9d} {pos:9d} {sign(neg, pos):12.4f} {rs[len(rs) // 2]:8.2f}")
    out("\none measure alone as the score: reported subcomplexes recovered of 66"); out(f"{'':30s}" + "".join(f"{m:>22s}" for m in W.METHODS)); res["alone as the score"] = {}
    for k, fn in (("buried surface", lambda x: x["s"]), ("rugosity", lambda x: max(x["rugosity"], 1e-6)), ("interdigitation", lambda x: math.exp(x["interdigitation"] / 5.0)), ("planarity", lambda x: x["planarity"])):
        t = {m: 0.0 for m in W.METHODS}
        for p in P:
            c = W.cases[p]; E = [(x["a"], x["b"], fn(x)) for x in c["I"]]
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m] += sum(c["score"](tr) for tr in ts) / len(ts)
        res["alone as the score"][k] = t; out(f"{k:30s}" + "".join(f"{t[m]:>22.1f}" for m in W.METHODS))
    def loo(desc):
        keep = W.DESC; W.DESC = desc; t = {m: 0.0 for m in W.METHODS}
        for p in P:
            c = W.cases[p]; line, imp = W.learn([q for q in P if q != p]); E = W.scored(c["I"], line, imp)
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m] += sum(c["score"](tr) for tr in ts) / len(ts)
        line, imp = W.learn(P); W.DESC = keep; return t, imp
    base = W.DESC; out(f"\nscore weighted by importance, each complex left out: reported subcomplexes recovered of {sum(c['n'] for c in W.cases.values())}"); out(f"{'descriptors':52s}" + "".join(f"{m:>22s}" for m in W.METHODS)); res["weighted, left out"] = {}
    for label, desc in (("size and the five earlier descriptors", base), ("size and the shape measures", SHAPE), ("size, the five earlier and the shape measures", base + SHAPE), ("the same without box dimension", base + tuple(k for k in SHAPE if k != "box_dimension")),
                        ("size, the five earlier, rugosity and interdigitation", base + ("rugosity", "interdigitation"))):
        t, imp = loo(desc); res["weighted, left out"][label] = dict(recovered=t, importance=imp); out(f"{label:52s}" + "".join(f"{t[m]:>22.1f}" for m in W.METHODS))
    out("importances with all descriptors, from the 25 complexes: " + ", ".join(f"{k} {v:+.2f}" for k, v in res["weighted, left out"]["size, the five earlier and the shape measures"]["importance"].items()))
    json.dump(res, open(os.path.join(HERE, "shape3d_test.json"), "w"), indent=1); open(os.path.join(HERE, "shape3d_test.txt"), "w").write("\n".join(L) + "\n")
