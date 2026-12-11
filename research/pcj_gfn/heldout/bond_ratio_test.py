"""The ratio of hydrogen-bond-range pairs to van der Waals contacts at an interface: as a correction factor on its size, and as a
descriptor beside the others.

Ratio of an interface (bond_range_features.py): log((hb + 0.5) / (vdw + 0.5)), hb = N or O with N or O within 3.5 A, vdw = other
heavy-atom pairs within 4.5 A.  Two uses:
  correction factor   size' = size * exp(c * z), z the ratio standardised within the complex; c swept over a grid and then chosen by
                      leaving each complex out (the grid value best on the other complexes, the smallest |c| in a tie).  c = 0 is
                      buried surface alone.
  descriptor          the ratio in the score of importance_weighted_test.py, added to the six descriptors published there, or in
                      place of hydrogen-bond density, with the importances computed from the other 24 complexes as there.
Reported for the 21 complexes of Peterson et al. (52 reported subcomplexes) and for all 25 (66).  The last part measures how far the
ratio and hydrogen-bond density are the same quantity.

  python3 bond_ratio_test.py   ->  bond_ratio_test.json, bond_ratio_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman
bsa = json.load(open(os.path.join(HERE, "bsa_tables.json"))); BR = json.load(open(os.path.join(HERE, "bond_range_features.json")))
P = list(W.cases); PET = [p for p in P if p in bsa]
RATIO = {p: {frozenset((x["a"], x["b"])): math.log((x["hydrogen_bond_range"] + 0.5) / (x["van_der_waals"] + 0.5)) for x in BR[p]} for p in P}
for p in P:
    for x in W.cases[p]["I"]: x["hb/vdw"] = RATIO[p][frozenset((x["a"], x["b"]))]
BASE = ("apolar fraction", "hot-spot fraction", "uncharged fraction", "hydrogen-bond density", "least compact chain")
GRID = (-0.6, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
mean = lambda m, ch, E, sc: (lambda ts: sum(sc(t) for t in ts) / len(ts))(CT.trees(m, ch, E))
def zed(v):
    m = sum(v) / len(v); sd = math.sqrt(sum((u - m) ** 2 for u in v) / len(v)); return [(u - m) / sd if sd > 1e-12 else 0.0 for u in v]
def edges(p, c):
    cs = W.cases[p]; z = zed([RATIO[p][frozenset((a, b))] for a, b, s in cs["E"]])
    return [(a, b, s * math.exp(c * zi)) for (a, b, s), zi in zip(cs["E"], z)]

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {"reported": {"peterson21": sum(W.cases[p]["n"] for p in PET), "all25": sum(W.cases[p]["n"] for p in P)}}
    per = {}
    for c in GRID:
        for p in P:
            cs = W.cases[p]; E = edges(p, c)
            for m in W.METHODS: per[(c, p, m)] = mean(m, cs["ch"], E, cs["score"])
    tot = lambda c, m, S: sum(per[(c, p, m)] for p in S)
    out("correction factor on the size: reported subcomplexes recovered of %d (21 complexes) | of %d (all 25)" % (res["reported"]["peterson21"], res["reported"]["all25"]))
    out("%6s" % "c" + "".join("%24s" % m for m in W.METHODS))
    for c in GRID:
        out("%+6.2f" % c + "".join("%11.2f |%10.2f " % (tot(c, m, PET), tot(c, m, P)) for m in W.METHODS))
        res.setdefault("grid", {})["%+.2f" % c] = {m: {"peterson21": tot(c, m, PET), "all25": tot(c, m, P)} for m in W.METHODS}
    out("\nc chosen by leaving each complex out")
    for S, name in ((PET, "peterson21"), (P, "all25")):
        for m in W.METHODS:
            s = 0.0; picks = {}
            for p in S:
                best = max(GRID, key=lambda c: (sum(per[(c, q, m)] for q in S if q != p), -abs(c))); s += per[(best, p, m)]; picks[p] = best
            res.setdefault("left_out", {}).setdefault(name, {})[m] = {"recovered": s, "c_zero": tot(0.0, m, S), "picks": picks}
            out("  %-22s %-11s %6.2f  (c = 0: %6.2f)" % (m, name, s, tot(0.0, m, S)))
    out("\nthe ratio as a descriptor, importances from the other 24 complexes")
    out("%-32s" % "" + "".join("%26s" % m for m in W.METHODS)); out("%-32s" % "" + "".join("%13s%13s" % ("of 52", "of 66") for m in W.METHODS))
    for name, desc in (("size alone", None), ("six descriptors, as published", BASE), ("the six and the ratio", BASE + ("hb/vdw",)),
                       ("hydrogen-bond density -> ratio", tuple(k for k in BASE if k != "hydrogen-bond density") + ("hb/vdw",)), ("size and the ratio", ("hb/vdw",))):
        W.DESC = BASE if desc is None else desc; q = {}
        for p in P:
            line, imp = W.learn([x for x in P if x != p]); cs = W.cases[p]; E = cs["E"] if desc is None else W.scored(cs["I"], line, imp)
            for m in W.METHODS: q[(p, m)] = mean(m, cs["ch"], E, cs["score"])
        row = {m: {"peterson21": sum(q[(p, m)] for p in PET), "all25": sum(q[(p, m)] for p in P)} for m in W.METHODS}
        res.setdefault("descriptor", {})[name] = row
        out("%-32s" % name + "".join("%13.2f%13.2f" % (row[m]["peterson21"], row[m]["all25"]) for m in W.METHODS))
    W.DESC = BASE + ("hb/vdw",); line, imp = W.learn(P); res["importances_all_25"] = imp
    out("\nimportances from all 25 complexes: " + ", ".join("%s %+0.2f" % (k, v) for k, v in imp.items()))
    rs = []
    for p in P:
        I = W.cases[p]["I"]; c = spearman([x["hydrogen-bond density"] for x in I], [x["hb/vdw"] for x in I])
        if c is not None: rs.append(c)
    pooled = spearman([x["hydrogen-bond density"] for p in P for x in W.cases[p]["I"]], [x["hb/vdw"] for p in P for x in W.cases[p]["I"]])
    rs.sort(); med = rs[len(rs) // 2] if len(rs) % 2 else (rs[len(rs) // 2 - 1] + rs[len(rs) // 2]) / 2
    res["same_quantity"] = {"median_spearman": med, "above_0.8": sum(c > 0.8 for c in rs), "complexes": len(rs), "pooled_spearman": pooled}
    out("the ratio against hydrogen-bond density: median Spearman %+0.3f over %d complexes, above +0.8 in %d of them, %+0.3f over the %d interfaces pooled"
        % (med, len(rs), sum(c > 0.8 for c in rs), pooled, sum(len(W.cases[p]["I"]) for p in P)))
    json.dump(res, open(os.path.join(HERE, "bond_ratio_test.json"), "w"), indent=1)
    open(os.path.join(HERE, "bond_ratio_test.txt"), "w").write("\n".join(L) + "\n")
