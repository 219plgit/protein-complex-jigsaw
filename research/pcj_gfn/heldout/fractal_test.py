"""Does the roughness of an interface, measured as the fractal dimension of its surface, say more about the order of assembly than size?

Scores of an interface, fixed before the calculation (fractal_features.json):
  buried surface                      the reference
  roughness                           the fractal dimension D of the interface patch (rougher surfaces interlock and would bind first)
  smoothness                          4 - D (the opposite hypothesis: smooth, flat patches bind first)
  surface x roughness above 2         buried surface x (D - 2)
  roughness beyond size               D minus the value expected for an interface of that size (straight line of D on the logarithm of
                                      buried surface, fitted over the interfaces of the 21 complexes): D rises with size, Spearman 0.79
  surface x roughness beyond size     buried surface x exp(4 x that difference)
Methods, protocol and sets as in composition_test.py: the score with the highest total on the 21 complexes is chosen for each method
and read on the complexes that play no part in the choice.

  python3 fractal_test.py   ->  fractal_test.json, fractal_test.txt"""
import sys, os, json, itertools, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT
from heldout_test import SETS
SCORES = {"buried surface": lambda s, f: s, "roughness": lambda s, f: f["D"], "smoothness": lambda s, f: 4 - f["D"], "surface x roughness above 2": lambda s, f: s * (f["D"] - 2),
          "roughness beyond size": lambda s, f: 1 + f["D"] - (FIT[0] + FIT[1] * math.log(s)), "surface x roughness beyond size": lambda s, f: s * math.exp(4 * (f["D"] - (FIT[0] + FIT[1] * math.log(s))))}
FIT = [0.0, 0.0]
METHODS = ("pairwise size rule", "subcomplex size rule", "PCJ with time")
CAP = 2000; TOL = 0.02
def trees(method, ch, E):
    if method == "pairwise size rule": return B.pairwise_rule(ch, E, TOL)[:CAP]
    if method == "subcomplex size rule": return B.subcomplex_rule(ch, E, None, TOL)[:CAP]
    return B.pcj(ch, E, "time")[0][:CAP]

if __name__ == "__main__":
    G = json.load(open(os.path.join(HERE, "fractal_features.json"))); F = {}
    for p, v in G.items():
        Ds = [x["fractal_dimension"] for x in v if x["fractal_dimension"] is not None]; mean = sum(Ds) / len(Ds)
        F[p] = [dict(a=x["a"], b=x["b"], D=x["fractal_dimension"] if x["fractal_dimension"] is not None else mean) for x in v]; L = []; res = {}
    def out(x): L.append(x); print(x, flush=True)
    _b = json.load(open(os.path.join(HERE, "bsa_tables.json"))); xs = []; ys = []
    for p, d in _b.items():
        sz = {frozenset((e["a"], e["b"])): e["buried_surface"] for e in d["interfaces"]}
        for x in F[p]: xs.append(math.log(sz[frozenset((x["a"], x["b"]))])); ys.append(x["D"])
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys); FIT[1] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); FIT[0] = my - FIT[1] * mx
    def table(pdb, d_interfaces, size):   # {score name: [(a, b, value)]}
        f = {frozenset((x["a"], x["b"])): x for x in F[pdb]}; return {k: [(a, b, max(fn(s, f[frozenset((a, b))]), 1e-6)) for a, b, s in size] for k, fn in SCORES.items()}
    # 1. the 21 complexes
    bsa = json.load(open(os.path.join(HERE, "bsa_tables.json"))); tot = {(m, k): 0.0 for m in METHODS for k in SCORES}; per = {}
    for pdb, d in bsa.items():
        ch = d["chains"]; rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in ch}); tb = table(pdb, None, [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
        for k, E in tb.items():
            for m in METHODS:
                sc = [B.score(B.clusters_of(t), rep, kind) for t in trees(m, ch, E)]; r = sum(s[1] for s in sc) / len(sc); tot[(m, k)] += r; per[(pdb, m, k)] = r
    out("21 complexes of Peterson et al.: reported subcomplexes recovered, of 52"); out(f"{'':34s}" + "".join(f"{m:>22s}" for m in METHODS))
    for k in SCORES: out(f"{k:34s}" + "".join(f"{tot[(m, k)]:>22.2f}" for m in METHODS))
    chosen = {m: max(SCORES, key=lambda k: (tot[(m, k)], -list(SCORES).index(k))) for m in METHODS}; out("chosen: " + json.dumps(chosen))
    res["21 complexes"] = {m: {k: tot[(m, k)] for k in SCORES} for m in METHODS}; res["chosen"] = chosen
    # 2. the four complexes of Marsh et al.
    net = json.load(open(os.path.join(HERE, "independent_networks.json"))); tot4 = {(m, k): 0.0 for m in METHODS for k in SCORES}
    for pdb, d in net.items():
        ch = d["chains"]; _, _, _, kind, reported = SETS[pdb]; tb = table(pdb, None, [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
        for k, E in tb.items():
            for m in METHODS:
                ts = trees(m, ch, E); tot4[(m, k)] += sum(I4.score(B.clusters_of(t), reported, kind, ch) for t in ts) / len(ts)
    out("\n4 complexes of Marsh et al.: reported subcomplexes recovered, of 14"); out(f"{'':34s}" + "".join(f"{m:>22s}" for m in METHODS))
    for k in SCORES: out(f"{k:34s}" + "".join(f"{tot4[(m, k)]:>22.2f}" for m in METHODS))
    res["4 complexes"] = {m: {k: tot4[(m, k)] for k in SCORES} for m in METHODS}
    # 3. polymerase II and the half-proteasomes
    lnet = json.load(open(os.path.join(HERE, "large_networks.json"))); res["large"] = {}
    for pdb, d in lnet.items():
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; tb = table(pdb, None, size)
        for sname, (sc, srep, stests) in sub.items():
            out(f"\n{pdb} {sname} ({len(sc)} chains): reported recovered of {len(srep)}; share of triples in the known order"); out(f"{'':34s}" + "".join(f"{m:>22s}" for m in METHODS)); test = next(iter(stests))
            for k, E in tb.items():
                Es = [e for e in E if e[0] in sc and e[1] in sc]; row = {}
                for m in METHODS:
                    ts = trees(m, sc, Es); row[m] = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200]))
                res["large"].setdefault(f"{pdb}, {sname}", {})[k] = row; out(f"{k:34s}" + "".join(f"{row[m][0]:>14.2f} {row[m][1]:>7.3f}" for m in METHODS))
    # 4. complex I, size rules
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"]); P = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])
    known = [(q, p, a) for a in Ncore for q in Qcore for p in P]; tb = table("7ARD", None, [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in d["interfaces"]]); res["complex I"] = {}
    out("\ncomplex I (51 chains): share of triples with the Q module and the membrane arm together first (known order)"); out(f"{'':34s}" + "".join(f"{m:>22s}" for m in METHODS[:2]))
    for k, E in tb.items():
        row = {}
        for m in METHODS[:2]:
            ts = trees(m, chains, E)[:20]; row[m] = sum(LT.order3(t, known) for t in ts) / len(ts)
        res["complex I"][k] = row; out(f"{k:34s}" + "".join(f"{row[m]:>22.3f}" for m in METHODS[:2]))
    json.dump(res, open(os.path.join(HERE, "fractal_test.json"), "w"), indent=1); open(os.path.join(HERE, "fractal_test.txt"), "w").write("\n".join(L) + "\n")
