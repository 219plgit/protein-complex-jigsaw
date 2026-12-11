"""Several descriptors of an interface in one score, each weighted by its importance, tested by leaving each complex out.

Descriptors: the logarithm of buried surface, and five others taken beyond size (minus the straight line on the logarithm of buried
surface): apolar fraction, hot-spot fraction, uncharged fraction, hydrogen-bond density, the least compact chain.  Roughness
(fractal_test.py) was a sixth in the first run; its importance was 0.00 and it is left out (totals with it: 47.9, 47.5, 45.0).
Importance of a descriptor: minus the median, over complexes, of its Spearman correlation with the closing step of the interfaces
(early_interfaces_test.py); positive when the descriptor goes with closing early, larger when it does so more consistently.
Score of an interface:  exp( sum over descriptors of importance x z ),  z = the descriptor standardised within the complex.
No weight is searched.  Leaving out: for each of the 25 complexes with reported subcomplexes, the lines on size and the importances are
computed from the other 24, and the complex is scored with them (reported subcomplexes recovered by the pairwise rule, the subcomplex
rule and the most probable tree of PCJ with time).  Compared with: buried surface alone; and the same score with all 25 complexes used
for the importances (not left out).  The importances from all 25 are then applied to RNA polymerase II, the half-proteasomes and
complex I, which play no part.

  python3 importance_weighted_test.py   ->  importance_weighted_test.json, importance_weighted_test.txt"""
import sys, os, json, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT, composition_test as CT
from heldout_test import SETS
from early_strong_test import spearman, connected
ld = lambda f: json.load(open(os.path.join(HERE, f)))
bsa, ind, lar, FR, CO, HB = ld("bsa_tables.json"), ld("independent_networks.json"), ld("large_networks.json"), ld("fractal_features.json"), ld("composition_features.json"), ld("hbond_disorder_features.json")
DESC = ("apolar fraction", "hot-spot fraction", "uncharged fraction", "hydrogen-bond density", "least compact chain"); METHODS = CT.METHODS
WITH_ROUGHNESS = DESC + ("roughness",)

def interfaces(pdb, size):
    fr = {frozenset((x["a"], x["b"])): x for x in FR[pdb]}; co = {frozenset((x["a"], x["b"])): x for x in CO[pdb]}; hb = {frozenset((x["a"], x["b"])): x for x in HB[pdb]["interfaces"]}; cr = HB[pdb]["chains"]; out = []
    for a, b, s in size:
        k = frozenset((a, b)); res = co[k]["residues"]
        out.append({"a": a, "b": b, "s": s, "apolar fraction": CT.frac(res, lambda q: q not in CT.POLAR), "hot-spot fraction": CT.frac(res, lambda q: q in CT.HOT), "uncharged fraction": 1 - CT.frac(res, lambda q: q in CT.CH),
                    "hydrogen-bond density": 100.0 * hb[k]["hydrogen_bonds"] / s, "least compact chain": max(cr[a]["compactness_ratio"], cr[b]["compactness_ratio"]), "roughness": fr[k]["fractal_dimension"]})
    return out

def reported_sets(ch, E, spec_list, kind, marsh):
    sets = []
    for r in spec_list:
        spec = r[1] if marsh else r
        if spec == "minus R2": sets += [[c for c in ch if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
        elif isinstance(spec, str): sets.append(list(spec))
        elif isinstance(spec, dict): sets += [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in ch if kind[c] == k], q) for k, q in spec.items()])]
        else: sets += [list(x) for x in spec]
    return [set(x) for x in sets if len(set(x)) < len(ch) and connected(x, E)]

cases = {}
for pdb, d in bsa.items():
    ch = d["chains"]; E = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; kind = B.KIND.get(pdb, {c: c for c in ch}); rep = B.REPORTED[pdb]
    cases[pdb] = dict(ch=ch, E=E, I=interfaces(pdb, E), sets=reported_sets(ch, E, sum(rep, []) if isinstance(rep[0], list) else rep, kind, False), score=lambda t, rep=rep, kind=kind: B.score(B.clusters_of(t), rep, kind)[1], n=B.score([], rep, kind)[2])
for pdb, d in ind.items():
    ch = d["chains"]; E = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; _, _, _, kind, reported = SETS[pdb]
    cases[pdb] = dict(ch=ch, E=E, I=interfaces(pdb, E), sets=reported_sets(ch, E, reported, kind, True), score=lambda t, reported=reported, kind=kind, ch=ch: I4.score(B.clusters_of(t), reported, kind, ch), n=len(reported))
for c in cases.values():
    for x in c["I"]: x["step"] = min([len(t) for t in c["sets"] if x["a"] in t and x["b"] in t] or [len(c["ch"])])

def learn(train):
    allr = [x for p in train for x in cases[p]["I"]]; lx = [math.log(x["s"]) for x in allr]; mx = sum(lx) / len(lx); line = {}
    for k in DESC:
        y = [x[k] for x in allr]; my = sum(y) / len(y); b1 = sum((u - mx) * (v - my) for u, v in zip(lx, y)) / sum((u - mx) ** 2 for u in lx); line[k] = (my - b1 * mx, b1)
    imp = {}
    for k in ("size",) + DESC:
        val = (lambda x: math.log(x["s"])) if k == "size" else (lambda x, k=k: x[k] - (line[k][0] + line[k][1] * math.log(x["s"]))); rs = []
        for p in train:
            c = spearman([val(x) for x in cases[p]["I"]], [x["step"] for x in cases[p]["I"]])
            if c is not None: rs.append(c)
        rs.sort(); imp[k] = -(rs[len(rs) // 2] if len(rs) % 2 else (rs[len(rs) // 2 - 1] + rs[len(rs) // 2]) / 2)
    return line, imp

def scored(I, line, imp):
    def z(v):
        m = sum(v) / len(v); sd = math.sqrt(sum((u - m) ** 2 for u in v) / len(v)); return [(u - m) / sd if sd > 1e-12 else 0.0 for u in v]
    tot = [imp["size"] * u for u in z([math.log(x["s"]) for x in I])]
    for k in DESC:
        for i, u in enumerate(z([x[k] - (line[k][0] + line[k][1] * math.log(x["s"])) for x in I])): tot[i] += imp[k] * u
    return [(x["a"], x["b"], math.exp(t)) for x, t in zip(I, tot)]

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; P = list(cases); mean = lambda m, ch, E, sc: (lambda ts: sum(sc(t) for t in ts) / len(ts))(CT.trees(m, ch, E))
    line_all, imp_all = learn(P); out("importance of each descriptor, from all 25 complexes: " + ", ".join(f"{k} {v:+.2f}" for k, v in imp_all.items())); res["importance_all_25"] = imp_all
    tot = {(m, w): 0.0 for m in METHODS for w in ("buried surface", "weighted, all 25", "weighted, left out")}; per = {}
    for p in P:
        c = cases[p]; line, imp = learn([q for q in P if q != p])
        for w, E in (("buried surface", c["E"]), ("weighted, all 25", scored(c["I"], line_all, imp_all)), ("weighted, left out", scored(c["I"], line, imp))):
            for m in METHODS: r = mean(m, c["ch"], E, c["score"]); tot[(m, w)] += r; per[(p, m, w)] = r
    n = sum(c["n"] for c in cases.values()); out(f"\n25 complexes, reported subcomplexes recovered of {n}"); out(f"{'':24s}" + "".join(f"{m:>22s}" for m in METHODS))
    for w in ("buried surface", "weighted, all 25", "weighted, left out"): out(f"{w:24s}" + "".join(f"{tot[(m, w)]:>22.2f}" for m in METHODS))
    res["25 complexes"] = {w: {m: tot[(m, w)] for m in METHODS} for w in ("buried surface", "weighted, all 25", "weighted, left out")}; res["reported"] = n
    for m in METHODS:
        better = sum(per[(p, m, "weighted, left out")] > per[(p, m, "buried surface")] + 1e-9 for p in P); worse = sum(per[(p, m, "weighted, left out")] < per[(p, m, "buried surface")] - 1e-9 for p in P)
        res.setdefault("left out against buried surface", {})[m] = dict(better=better, worse=worse); out(f"  {m}: left out against buried surface, complexes better {better}, worse {worse}")
    res["lines_on_log_buried_surface_all_25"] = {k: dict(intercept=v[0], slope=v[1]) for k, v in line_all.items()}
    def loo(desc):
        global DESC
        keep = DESC; DESC = desc; t = {m: 0.0 for m in METHODS}
        for p in P:
            c = cases[p]; line, imp = learn([q for q in P if q != p]); E = scored(c["I"], line, imp)
            for m in METHODS: t[m] += mean(m, c["ch"], E, c["score"])
        DESC = keep; return t
    out("\nwhich descriptors do the work (each complex left out):"); res["ablation"] = {}
    for label, desc in [("size alone", ())] + [("size + " + k, (k,)) for k in DESC] + [("all without " + k, tuple(x for x in DESC if x != k)) for k in DESC] + [("all, with roughness", WITH_ROUGHNESS)]:
        t = loo(desc); res["ablation"][label] = t; out(f"  {label:36s}" + "".join(f"{t[m]:>10.1f}" for m in METHODS))
    res["large"] = {}
    for pdb, d in lar.items():
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        for sname, (sc, srep, stests) in sub.items():
            Es = [e for e in size if e[0] in sc and e[1] in sc]; test = next(iter(stests)); out(f"\n{pdb} {sname}: reported recovered of {len(srep)} (share of triples in the known order): buried surface -> weighted")
            for m in METHODS:
                r = []
                for E in (Es, scored(interfaces(pdb, Es), line_all, imp_all)): ts = CT.trees(m, sc, E); r.append((sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200])))
                res["large"].setdefault(f"{pdb}, {sname}", {})[m] = r; out(f"  {m:22s} {r[0][0]:.2f} ({r[0][1]:.3f}) -> {r[1][0]:.2f} ({r[1][1]:.3f})")
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; known = [(q, p, a) for a in ix(["24 kDa", "51 kDa", "75 kDa", "B8"]) for q in ix(["ND7", "ND9", "PSST", "TYKY"]) for p in ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])]
    size = [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in d["interfaces"]]; res["complex I"] = {}; out("\ncomplex I: share of triples in the known order: buried surface -> weighted")
    for m in METHODS[:2]:
        r = []
        for E in (size, scored(interfaces("7ARD", size), line_all, imp_all)): ts = CT.trees(m, chains, E)[:20]; r.append(sum(LT.order3(t, known) for t in ts) / len(ts))
        res["complex I"][m] = r; out(f"  {m:22s} {r[0]:.3f} -> {r[1]:.3f}")
    json.dump(res, open(os.path.join(HERE, "importance_weighted_test.json"), "w"), indent=1); open(os.path.join(HERE, "importance_weighted_test.txt"), "w").write("\n".join(L) + "\n")
