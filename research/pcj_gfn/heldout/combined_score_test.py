"""A weighted combination of size and composition, with composition counting more in small interfaces.

Score of an interface:   S x exp( g x ( b1 x (apolar - mean) + b2 x (uncharged - mean) + b3 x (hot-spot - mean) ) )
S = buried surface; the three fractions are those of composition_test.py, each minus its mean over the interfaces of the complex;
g = 1 for every interface ("all"), or 1 only for the interfaces below the median size of the complex and 0 for the others ("small").
The weights b1, b2, b3 are taken from the grid 0, 2, 4, 8 (b = 0 everywhere is the buried surface alone).
Because the weights are fitted, the 21 complexes of Peterson et al. are used by leaving one complex out: the weights and g are chosen
on the other 20 (highest total; the smallest sum of weights when equal) and the complex left out is scored with them.  The weights
chosen on all 21 are then read on the complexes that play no part in the fit (Marsh et al.; polymerase II; half-proteasomes; complex I
for the size rules).

  python3 combined_score_test.py   ->  combined_score_test.json, combined_score_test.txt"""
import sys, os, json, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT, composition_test as CT
from heldout_test import SETS
GRID = (0, 2, 4, 8); MODELS = [(g, b) for g in ("all", "small") for b in itertools.product(GRID, repeat=3) if any(b)] ; MODELS = [("all", (0, 0, 0))] + MODELS
FE = (lambda f: CT.frac(f["residues"], lambda k: k not in CT.POLAR), lambda f: 1 - CT.frac(f["residues"], lambda k: k in CT.CH), lambda f: CT.frac(f["residues"], lambda k: k in CT.HOT))
METHODS = ("pairwise size rule", "subcomplex size rule", "PCJ with time")

def scored(size, feats, model):
    g, b = model; f = {frozenset((x["a"], x["b"])): x for x in feats}; X = [[fe(f[frozenset((a, c))]) for fe in FE] for a, c, _ in size]; mu = [sum(x[i] for x in X) / len(X) for i in range(3)]
    med = sorted(s for _, _, s in size)[len(size) // 2]
    return [(a, c, s * math.exp((1.0 if g == "all" or s < med else 0.0) * sum(b[i] * (x[i] - mu[i]) for i in range(3)))) for (a, c, s), x in zip(size, X)]

if __name__ == "__main__":
    F = json.load(open(os.path.join(HERE, "composition_features.json"))); bsa = json.load(open(os.path.join(HERE, "bsa_tables.json"))); L = []; res = {}
    def out(x): L.append(x); print(x, flush=True)
    R = {}                                            # (method, model, pdb) -> recovered
    for pdb, d in bsa.items():
        ch = d["chains"]; rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in ch}); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        for model in MODELS:
            E = scored(size, F[pdb], model)
            for m in METHODS:
                sc = [B.score(B.clusters_of(t), rep, kind) for t in CT.trees(m, ch, E)]; R[(m, model, pdb)] = sum(s[1] for s in sc) / len(sc)
    P = list(bsa); best = lambda m, pool: max(MODELS, key=lambda mo: (round(sum(R[(m, mo, p)] for p in pool), 6), -sum(mo[1]), mo[0] == "all"))
    out("21 complexes of Peterson et al., reported subcomplexes recovered of 52"); res["21 complexes"] = {}; chosen = {}
    for m in METHODS:
        base = sum(R[(m, MODELS[0], p)] for p in P); cv = sum(R[(m, best(m, [q for q in P if q != p]), p)] for p in P); mo = best(m, P); fit = sum(R[(m, mo, p)] for p in P); chosen[m] = mo
        ball = max(sum(R[(m, x, p)] for p in P) for x in MODELS if x[0] == "all"); bsm = max(sum(R[(m, x, p)] for p in P) for x in MODELS if x[0] == "small")
        res["21 complexes"][m] = dict(buried_surface=base, fitted_on_all=fit, left_one_out=cv, chosen=dict(g=mo[0], apolar=mo[1][0], uncharged=mo[1][1], hot_spot=mo[1][2]), best_with_g_all=ball, best_with_g_small=bsm)
        out(f"  {m:22s} buried surface {base:5.2f} | fitted on all 21: {fit:5.2f} (g = {mo[0]}, weights apolar {mo[1][0]}, uncharged {mo[1][1]}, hot-spot {mo[1][2]}) | each complex left out in turn: {cv:5.2f} | best with g = all {ball:5.2f}, g = small {bsm:5.2f}")
    # independent complexes, with the weights chosen on all 21
    net = json.load(open(os.path.join(HERE, "independent_networks.json"))); res["4 complexes"] = {}; out("\n4 complexes of Marsh et al., of 14: buried surface -> chosen weights")
    for m in METHODS:
        r = []
        for mo in (MODELS[0], chosen[m]):
            t = 0.0
            for pdb, d in net.items():
                ch = d["chains"]; _, _, _, kind, reported = SETS[pdb]; ts = CT.trees(m, ch, scored([(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]], F[pdb], mo)); t += sum(I4.score(B.clusters_of(x), reported, kind, ch) for x in ts) / len(ts)
            r.append(t)
        res["4 complexes"][m] = r; out(f"  {m:22s} {r[0]:5.2f} -> {r[1]:5.2f}")
    lnet = json.load(open(os.path.join(HERE, "large_networks.json"))); res["large"] = {}
    for pdb, d in lnet.items():
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        for sname, (sc, srep, stests) in sub.items():
            test = next(iter(stests)); out(f"\n{pdb} {sname}: reported recovered of {len(srep)}, and share of triples in the known order: buried surface -> chosen weights")
            for m in METHODS:
                r = []
                for mo in (MODELS[0], chosen[m]):
                    E = [e for e in scored(size, F[pdb], mo) if e[0] in sc and e[1] in sc]; ts = CT.trees(m, sc, E); r.append((sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200])))
                res["large"].setdefault(f"{pdb}, {sname}", {})[m] = r; out(f"  {m:22s} {r[0][0]:.2f} ({r[0][1]:.3f}) -> {r[1][0]:.2f} ({r[1][1]:.3f})")
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"]); Pm = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"]); known = [(q, p, a) for a in Ncore for q in Qcore for p in Pm]
    size = [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in d["interfaces"]]; res["complex I"] = {}; out("\ncomplex I: share of triples in the known order: buried surface -> chosen weights")
    for m in METHODS[:2]:
        r = []
        for mo in (MODELS[0], chosen[m]): ts = CT.trees(m, chains, scored(size, F["7ARD"], mo))[:20]; r.append(sum(LT.order3(t, known) for t in ts) / len(ts))
        res["complex I"][m] = r; out(f"  {m:22s} {r[0]:.3f} -> {r[1]:.3f}")
    json.dump(res, open(os.path.join(HERE, "combined_score_test.json"), "w"), indent=1); open(os.path.join(HERE, "combined_score_test.txt"), "w").write("\n".join(L) + "\n")
