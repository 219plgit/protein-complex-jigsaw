"""Do the distances between the atoms of two chains say when their interface closes?

Measures (distance_features.json): pairs within 4, 8 and 12 A; tightness (pairs within 4 A over pairs within 8 A); the sum of 1/d^2;
the exponent with which the number of pairs grows with distance; the correlation dimension of the interface region.
Hypothesis, written before the calculation: interfaces that are tight (a large share of the near neighbours in contact) and whose
region is filled in depth (a high correlation dimension) close early, and this adds to their size.
(1) Single interfaces, as in early_interfaces_test.py and shape3d_test.py: the Spearman correlation of each measure with the closing
    step within each of the 25 complexes, as it is and beyond size; sign test.
(1b) Size beyond a measure, and one measure alone as the score of the three methods.
(2) The measures as further descriptors of the score weighted by importance, each complex scored with importances from the other 24.
(3) The number of pairs within 12 A in place of buried surface as the size of an interface, on each set of complexes.

  python3 distance_test.py   ->  distance_test.json, distance_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
SH = json.load(open(os.path.join(HERE, "distance_features.json"))); SHAPE = ("pairs_4", "pairs_12", "distance_sum", "tightness", "cross_exponent", "correlation_dimension")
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
    for k in ("pairs_4", "distance_sum", "correlation_dimension"):
        X = [x[k] for x in allr]; mk = sum(X) / len(X); b1 = sum((u - mk) * (v - mx) for u, v in zip(X, lx)) / sum((u - mk) ** 2 for u in X); b0 = mx - b1 * mk; val = lambda x: math.log(x["s"]) - (b0 + b1 * x[k])
        rs = [c for c in (spearman([val(x) for x in W.cases[p]["I"]], [x["step"] for x in W.cases[p]["I"]]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort()
        res["size beyond shape"][k] = dict(negative=neg, positive=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=rs[len(rs) // 2]); out(f"{'size beyond ' + k:30s} {neg:9d} {pos:9d} {sign(neg, pos):12.4f} {rs[len(rs) // 2]:8.2f}")
    out("\none measure alone as the score: reported subcomplexes recovered of 66"); out(f"{'':30s}" + "".join(f"{m:>22s}" for m in W.METHODS)); res["alone as the score"] = {}
    for k, fn in (("buried surface", lambda x: x["s"]), ("pairs within 4 A", lambda x: x["pairs_4"]), ("pairs within 12 A", lambda x: x["pairs_12"]), ("sum of 1/d^2", lambda x: x["distance_sum"]), ("tightness", lambda x: x["tightness"]), ("correlation dimension", lambda x: x["correlation_dimension"])):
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
    base = W.DESC; out(f"\nscore weighted by importance, each complex left out: reported subcomplexes recovered of {sum(c['n'] for c in W.cases.values())}"); out(f"{'descriptors':62s}" + "".join(f"{m:>22s}" for m in W.METHODS)); res["weighted, left out"] = {}
    for label, desc in (("size and the five earlier descriptors", base), ("size, tightness and correlation dimension", ("tightness", "correlation_dimension")), ("size, the five earlier, tightness and correlation dimension", base + ("tightness", "correlation_dimension")),
                        ("size, the five earlier and tightness", base + ("tightness",)), ("size, the five earlier and correlation dimension", base + ("correlation_dimension",)), ("size, the five earlier and all distance measures", base + SHAPE)):
        t, imp = loo(desc); res["weighted, left out"][label] = dict(recovered=t, importance=imp); out(f"{label:62s}" + "".join(f"{t[m]:>22.1f}" for m in W.METHODS))
    out("importances with all descriptors, from the 25 complexes: " + ", ".join(f"{k} {v:+.2f}" for k, v in res["weighted, left out"]["size, the five earlier and all distance measures"]["importance"].items()))
    # (3) the number of pairs within 12 A as the size of an interface, set by set
    import large_test as LT
    ind = set(json.load(open(os.path.join(HERE, "independent_networks.json")))); g = lambda p: {frozenset((x["a"], x["b"])): x for x in SH[p]}; res["pairs within 12 A as the size"] = {}
    out("\nburied surface -> pairs within 12 A as the size of an interface (pairwise rule, subcomplex rule, PCJ with time)")
    for name, grp in (("21 complexes", [p for p in P if p not in ind]), ("4 complexes", [p for p in P if p in ind])):
        row = {}
        for k in ("s", "pairs_12"):
            t = {m: 0.0 for m in W.METHODS}
            for p in grp:
                c = W.cases[p]; E = [(x["a"], x["b"], x[k]) for x in c["I"]]
                for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m] += sum(c["score"](tr) for tr in ts) / len(ts)
            row[k] = t
        res["pairs within 12 A as the size"][name] = row; out(f"  {name:28s}" + "   ".join(f"{row['s'][m]:.1f} -> {row['pairs_12'][m]:.1f}" for m in W.METHODS))
    for pdb, d in json.load(open(os.path.join(HERE, "large_networks.json"))).items():
        ch, rep, tests, sub = LT.setup(pdb, d); gg = g(pdb)
        for sname, (sc, srep, stests) in sub.items():
            test = next(iter(stests)); row = {}
            for k in ("buried_surface", "pairs_12"):
                E = [(e["a"], e["b"], e[k] if k == "buried_surface" else gg[frozenset((e["a"], e["b"]))][k]) for e in d["interfaces"] if e["a"] in sc and e["b"] in sc]; row[k] = {}
                for m in W.METHODS: ts = CT.trees(m, sc, E); row[k][m] = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200]))
            res["pairs within 12 A as the size"][f"{pdb}, {sname}"] = row; out(f"  {pdb + ' ' + sname:28s}" + "   ".join(f"{row['buried_surface'][m][0]:.1f} ({row['buried_surface'][m][1]:.2f}) -> {row['pairs_12'][m][0]:.1f} ({row['pairs_12'][m][1]:.2f})" for m in W.METHODS))
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]; gg = g("7ARD")
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; known = [(q, p, a) for a in ix(["24 kDa", "51 kDa", "75 kDa", "B8"]) for q in ix(["ND7", "ND9", "PSST", "TYKY"]) for p in ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])]; row = {}
    for k in ("s", "pairs_12"):
        E = [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]] if k == "s" else gg[frozenset((e["a"], e["b"]))][k]) for e in d["interfaces"]]; row[k] = {}
        for m in W.METHODS[:2]: ts = CT.trees(m, chains, E)[:20]; row[k][m] = sum(LT.order3(t, known) for t in ts) / len(ts)
    res["pairs within 12 A as the size"]["complex I, known order of the modules"] = row; out(f"  {'complex I, known order':28s}" + "   ".join(f"{row['s'][m]:.2f} -> {row['pairs_12'][m]:.2f}" for m in W.METHODS[:2]))
    json.dump(res, open(os.path.join(HERE, "distance_test.json"), "w"), indent=1); open(os.path.join(HERE, "distance_test.txt"), "w").write("\n".join(L) + "\n")
