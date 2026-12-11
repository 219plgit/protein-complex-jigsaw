"""Atom pairs at every distance: which range of distances between the atoms of two chains says most about when their interface closes?

Measures (distance_profile_features.json): the number of atom pairs within r, for r = 4 to 24 A; the differences between two
distances, that is the number of pairs in each shell (4-6, 6-8, 8-10, 10-12, 12-16, 16-20, 20-24 A); and two measures of the form
of the profile that do not count pairs: the share of the pairs within 12 A that lie beyond 8 A (far share), and the slope of the
logarithm of the count on the logarithm of the distance between 6 and 16 A.
For every measure: (1) single interfaces, as in early_interfaces_test.py (complexes in which it goes with closing early and with
closing late, median correlation), and its correlation with buried surface; (2) the measure as the size of an interface for the
pairwise rule, the subcomplex rule and the most probable tree of PCJ with time, on the 21 complexes and on the four of Marsh et al.;
(3) for the distances and the shells, the larger complexes: reported subcomplexes of polymerase II and of the yeast half-proteasome,
and the known order of the modules of complex I under the size rules.
No distance was chosen beforehand except 12 A (distance_test.py); the whole table is shown so that it can be read as a curve.

  python3 distance_profile_test.py   ->  distance_profile_test.json, distance_profile_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT, large_test as LT
from early_strong_test import spearman, sign
DP = json.load(open(os.path.join(HERE, "distance_profile_features.json"))); R = (4, 5, 6, 8, 10, 12, 14, 16, 20, 24); SHELLS = ((4, 6), (6, 8), (8, 10), (10, 12), (12, 16), (16, 20), (20, 24))
def slope(p):
    x = [math.log(r) for r in (6, 8, 10, 12, 14, 16)]; y = [math.log(max(p[str(r)], 1)) for r in (6, 8, 10, 12, 14, 16)]; mx = sum(x) / 6; my = sum(y) / 6; return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
MEAS = {"buried surface": None}
for r in R: MEAS[f"pairs within {r} A"] = (lambda p, r=r: p[str(r)])
for a, b in SHELLS: MEAS[f"pairs between {a} and {b} A"] = (lambda p, a=a, b=b: p[str(b)] - p[str(a)])
MEAS["far share (8-12 over 12)"] = lambda p: (p["12"] - p["8"]) / p["12"]; MEAS["slope of the profile"] = slope
def table(pdb, pairs_size):
    g = {frozenset((x["a"], x["b"])): x["pairs"] for x in DP[pdb]}; return {k: [(a, b, s if fn is None else max(fn(g[frozenset((a, b))]), 1e-6)) for a, b, s in pairs_size] for k, fn in MEAS.items()}

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; P = list(W.cases); ind = set(json.load(open(os.path.join(HERE, "independent_networks.json"))))
    T = {p: table(p, [(x["a"], x["b"], x["s"]) for x in W.cases[p]["I"]]) for p in P}; step = {p: [x["step"] for x in W.cases[p]["I"]] for p in P}; size = [x["s"] for p in P for x in W.cases[p]["I"]]
    out(f"{'':30s} {'single interfaces':>24s} {'':>6s} | {'21 complexes, of 52':>26s} | {'4 complexes, of 14':>24s}")
    out(f"{'measure':30s} {'early':>6s} {'late':>5s} {'median':>7s} {'with size':>10s} | {'pairwise':>8s} {'subcompl.':>9s} {'PCJ time':>8s} | {'pairwise':>8s} {'subcompl.':>9s} {'PCJ time':>8s}")
    for k in MEAS:
        rs = [c for c in (spearman([e[2] for e in T[p][k]], step[p]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort(); ws = spearman([e[2] for p in P for e in T[p][k]], size); tot = {}
        for name, grp in (("21", [p for p in P if p not in ind]), ("4", [p for p in P if p in ind])):
            for m in W.METHODS:
                t = 0.0
                for p in grp: c = W.cases[p]; ts = CT.trees(m, c["ch"], T[p][k]); t += sum(c["score"](tr) for tr in ts) / len(ts)
                tot[(name, m)] = t
        res[k] = dict(early=neg, late=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=rs[len(rs) // 2], spearman_with_buried_surface=ws, recovered_21={m: tot[("21", m)] for m in W.METHODS}, recovered_4={m: tot[("4", m)] for m in W.METHODS})
        out(f"{k:30s} {neg:6d} {pos:5d} {rs[len(rs) // 2]:7.2f} {ws:10.2f} | " + " ".join(f"{tot[('21', m)]:8.1f}" for m in W.METHODS) + "  | " + " ".join(f"{tot[('4', m)]:8.1f}" for m in W.METHODS))
    # larger complexes
    lnet = json.load(open(os.path.join(HERE, "large_networks.json"))); J = os.path.join(HERE, "..", "joinflow"); d7 = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d7["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; known = [(q, p, a) for a in ix(["24 kDa", "51 kDa", "75 kDa", "B8"]) for q in ix(["ND7", "ND9", "PSST", "TYKY"]) for p in ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])]
    T7 = table("7ARD", [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in d7["interfaces"]]); big = {}
    for pdb in ("1WCM", "1RYP"):
        d = lnet[pdb]; ch, rep, tests, sub = LT.setup(pdb, d); sname, (sc, srep, stests) = next(iter(sub.items())); big[pdb] = (sc, srep, next(iter(stests.values())), table(pdb, [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"] if e["a"] in sc and e["b"] in sc]))
    out(f"\n{'larger complexes':30s} | polymerase II: recovered of 6 (pairwise, subcompl., PCJ time) | yeast half-proteasome: two alpha first, share of triples (same) | complex I: known order (pairwise, subcompl.)")
    for k in MEAS:
        if k.startswith("far") or k.startswith("slope"): continue
        row = {}
        for pdb in ("1WCM", "1RYP"):
            sc, srep, tri, tb = big[pdb]; row[pdb] = {}
            for m in W.METHODS: ts = CT.trees(m, sc, tb[k]); row[pdb][m] = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, tri) for t in ts[:200]) / len(ts[:200]))
        c1 = {m: (lambda ts: sum(LT.order3(t, known) for t in ts) / len(ts))(CT.trees(m, chains, T7[k])[:20]) for m in W.METHODS[:2]}
        res[k]["polymerase_II"] = row["1WCM"]; res[k]["yeast_half_proteasome"] = row["1RYP"]; res[k]["complex_I_known_order"] = c1
        out(f"{k:30s} | " + " ".join(f"{row['1WCM'][m][0]:5.1f}" for m in W.METHODS) + "   | " + " ".join(f"{row['1RYP'][m][1]:5.2f}" for m in W.METHODS) + "   | " + " ".join(f"{c1[m]:5.2f}" for m in W.METHODS[:2]))
    json.dump(res, open(os.path.join(HERE, "distance_profile_test.json"), "w"), indent=1); open(os.path.join(HERE, "distance_profile_test.txt"), "w").write("\n".join(L) + "\n")
