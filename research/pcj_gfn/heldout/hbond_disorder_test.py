"""Do hydrogen bonds, or chains that are not folded alone, say more about the order of assembly than buried surface?

Scores of an interface, fixed before the calculation (hbond_disorder_features.json):
  buried surface                          the reference
  hydrogen bonds                          number of N or O atom pairs of the two chains within 3.5 A (about ten in a typical interface)
  hydrogen-bond density                   hydrogen bonds per 100 A^2 of buried surface; does not depend on the size of the interface
  least compact chain                     the larger of the compactness ratios of the two chains (surface of the chain alone over the
                                          surface of a globular protein of its mass): chains that are extended or wrapped around a
                                          partner are unlikely to be folded alone and would bind early (folding on binding)
  surface x least compact chain           size weighted by it
  hydrogen bonds x least compact chain
Methods, protocol and sets as in composition_test.py: the score with the highest total on the 21 complexes is chosen for each method
and read on the complexes that play no part in the choice.

  python3 hbond_disorder_test.py   ->  hbond_disorder_test.json, hbond_disorder_test.txt"""
import sys, os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT
from heldout_test import SETS
def _r(f): return max(f["ra"], f["rb"])
SCORES = {"buried surface": lambda s, f: s, "hydrogen bonds": lambda s, f: f["hb"], "hydrogen-bond density": lambda s, f: 100.0 * f["hb"] / s, "least compact chain": lambda s, f: _r(f),
          "surface x least compact chain": lambda s, f: s * _r(f), "hydrogen bonds x least compact chain": lambda s, f: f["hb"] * _r(f)}
METHODS = ("pairwise size rule", "subcomplex size rule", "PCJ with time")
CAP = 2000; TOL = 0.02
def trees(method, ch, E):
    if method == "pairwise size rule": return B.pairwise_rule(ch, E, TOL)[:CAP]
    if method == "subcomplex size rule": return B.subcomplex_rule(ch, E, None, TOL)[:CAP]
    return B.pcj(ch, E, "time")[0][:CAP]

if __name__ == "__main__":
    G = json.load(open(os.path.join(HERE, "hbond_disorder_features.json")))
    F = {p: [dict(a=x["a"], b=x["b"], hb=x["hydrogen_bonds"], ra=v["chains"][x["a"]]["compactness_ratio"], rb=v["chains"][x["b"]]["compactness_ratio"]) for x in v["interfaces"]] for p, v in G.items()}; L = []; res = {}
    def out(x): L.append(x); print(x, flush=True)
    def table(pdb, d_interfaces, size):   # {score name: [(a, b, value)]}
        f = {frozenset((x["a"], x["b"])): x for x in F[pdb]}; return {k: [(a, b, max(fn(s, f[frozenset((a, b))]), 1e-6)) for a, b, s in size] for k, fn in SCORES.items()}
    # 1. the 21 complexes
    bsa = json.load(open(os.path.join(HERE, "bsa_tables.json"))); tot = {(m, k): 0.0 for m in METHODS for k in SCORES}; per = {}
    for pdb, d in bsa.items():
        ch = d["chains"]; rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in ch}); tb = table(pdb, None, [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
        for k, E in tb.items():
            for m in METHODS:
                sc = [B.score(B.clusters_of(t), rep, kind) for t in trees(m, ch, E)]; r = sum(s[1] for s in sc) / len(sc); tot[(m, k)] += r; per[(pdb, m, k)] = r
    out("21 complexes of Peterson et al.: reported subcomplexes recovered, of 52"); out(f"{'':38s}" + "".join(f"{m:>22s}" for m in METHODS))
    for k in SCORES: out(f"{k:38s}" + "".join(f"{tot[(m, k)]:>22.2f}" for m in METHODS))
    chosen = {m: max(SCORES, key=lambda k: (tot[(m, k)], -list(SCORES).index(k))) for m in METHODS}; out("chosen: " + json.dumps(chosen))
    res["21 complexes"] = {m: {k: tot[(m, k)] for k in SCORES} for m in METHODS}; res["chosen"] = chosen
    # 2. the four complexes of Marsh et al.
    net = json.load(open(os.path.join(HERE, "independent_networks.json"))); tot4 = {(m, k): 0.0 for m in METHODS for k in SCORES}
    for pdb, d in net.items():
        ch = d["chains"]; _, _, _, kind, reported = SETS[pdb]; tb = table(pdb, None, [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
        for k, E in tb.items():
            for m in METHODS:
                ts = trees(m, ch, E); tot4[(m, k)] += sum(I4.score(B.clusters_of(t), reported, kind, ch) for t in ts) / len(ts)
    out("\n4 complexes of Marsh et al.: reported subcomplexes recovered, of 14"); out(f"{'':38s}" + "".join(f"{m:>22s}" for m in METHODS))
    for k in SCORES: out(f"{k:38s}" + "".join(f"{tot4[(m, k)]:>22.2f}" for m in METHODS))
    res["4 complexes"] = {m: {k: tot4[(m, k)] for k in SCORES} for m in METHODS}
    # 3. polymerase II and the half-proteasomes
    lnet = json.load(open(os.path.join(HERE, "large_networks.json"))); res["large"] = {}
    for pdb, d in lnet.items():
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; tb = table(pdb, None, size)
        for sname, (sc, srep, stests) in sub.items():
            out(f"\n{pdb} {sname} ({len(sc)} chains): reported recovered of {len(srep)}; share of triples in the known order"); out(f"{'':38s}" + "".join(f"{m:>22s}" for m in METHODS)); test = next(iter(stests))
            for k, E in tb.items():
                Es = [e for e in E if e[0] in sc and e[1] in sc]; row = {}
                for m in METHODS:
                    ts = trees(m, sc, Es); row[m] = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200]))
                res["large"].setdefault(f"{pdb}, {sname}", {})[k] = row; out(f"{k:38s}" + "".join(f"{row[m][0]:>14.2f} {row[m][1]:>7.3f}" for m in METHODS))
    # 4. complex I, size rules
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"]); P = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])
    known = [(q, p, a) for a in Ncore for q in Qcore for p in P]; tb = table("7ARD", None, [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in d["interfaces"]]); res["complex I"] = {}
    out("\ncomplex I (51 chains): share of triples with the Q module and the membrane arm together first (known order)"); out(f"{'':38s}" + "".join(f"{m:>22s}" for m in METHODS[:2]))
    for k, E in tb.items():
        row = {}
        for m in METHODS[:2]:
            ts = trees(m, chains, E)[:20]; row[m] = sum(LT.order3(t, known) for t in ts) / len(ts)
        res["complex I"][k] = row; out(f"{k:38s}" + "".join(f"{row[m]:>22.3f}" for m in METHODS[:2]))
    json.dump(res, open(os.path.join(HERE, "hbond_disorder_test.json"), "w"), indent=1); open(os.path.join(HERE, "hbond_disorder_test.txt"), "w").write("\n".join(L) + "\n")
