"""Three tendencies seen in single interfaces (early_interfaces_test.py), entered in one score without a fitted weight.

Declared after early_interfaces_test.py and before this calculation.  In the 25 complexes with reported subcomplexes, interfaces that
close early are more apolar, poorer in Trp, Tyr and Arg, and do not involve a chain that is extended when alone.  Score of an interface:
        buried surface x exp( z(apolar fraction) - z(hot-spot fraction) - z(least compact chain, beyond size) )
z = the property standardised over the interfaces of the complex (mean 0, standard deviation 1); "beyond size" = minus the straight line
on the logarithm of buried surface fitted over the 195 interfaces of the 25 complexes.  Every term has weight one.  Also shown: buried
surface with each term alone.
The 25 complexes suggested the three directions, so their totals are a description; the complexes that play no part are RNA polymerase
II, the two half-proteasomes and complex I.

  python3 declared_score_test.py   ->  declared_score_test.json, declared_score_test.txt"""
import sys, os, json, itertools, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT
from heldout_test import SETS
POLAR = {"ASP", "GLU", "LYS", "ARG", "HIS", "ASN", "GLN", "SER", "THR", "TYR"}; HOT = {"TRP", "TYR", "ARG"}
def frac(comp, pick): n = sum(comp.values()); return sum(v for k, v in comp.items() if pick(k)) / n if n else 0.0
SCORES = {"buried surface": lambda s, f: s, "surface, apolar first": lambda s, f: s * math.exp(f["za"]), "surface, hot-spot-rich last": lambda s, f: s * math.exp(-f["zh"]),
          "surface, extended chains last": lambda s, f: s * math.exp(-f["zc"]), "surface, all three": lambda s, f: s * math.exp(f["za"] - f["zh"] - f["zc"])}
METHODS = ("pairwise size rule", "subcomplex size rule", "PCJ with time")
CAP = 2000; TOL = 0.02
def trees(method, ch, E):
    if method == "pairwise size rule": return B.pairwise_rule(ch, E, TOL)[:CAP]
    if method == "subcomplex size rule": return B.subcomplex_rule(ch, E, None, TOL)[:CAP]
    return B.pcj(ch, E, "time")[0][:CAP]

if __name__ == "__main__":
    CO = json.load(open(os.path.join(HERE, "composition_features.json"))); HB = json.load(open(os.path.join(HERE, "hbond_disorder_features.json"))); SZ = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for p, d in json.load(open(os.path.join(HERE, src))).items(): SZ[p] = {frozenset((e["a"], e["b"])): e["buried_surface"] for e in d["interfaces"]}
    _c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "results", "bsa_7ARD.json")))["buried_surface"]; SZ["7ARD"] = {frozenset(k.split("+")): v for k, v in _c1.items()}
    raw = {p: [dict(a=x["a"], b=x["b"], s=SZ[p][frozenset((x["a"], x["b"]))], ap=frac(x["residues"], lambda q: q not in POLAR), hs=frac(x["residues"], lambda q: q in HOT),
                    cc=max(HB[p]["chains"][x["a"]]["compactness_ratio"], HB[p]["chains"][x["b"]]["compactness_ratio"])) for x in CO[p]] for p in CO}
    fitset = [r for p in list(json.load(open(os.path.join(HERE, "bsa_tables.json")))) + list(json.load(open(os.path.join(HERE, "independent_networks.json")))) for r in raw[p]]
    lx = [math.log(r["s"]) for r in fitset]; mx = sum(lx) / len(lx); my = sum(r["cc"] for r in fitset) / len(fitset); b1 = sum((x - mx) * (r["cc"] - my) for x, r in zip(lx, fitset)) / sum((x - mx) ** 2 for x in lx); b0 = my - b1 * mx
    def zs(v):
        m = sum(v) / len(v); sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) or 1.0; return [(x - m) / sd for x in v]
    F = {}
    for p, rs in raw.items():
        za = zs([r["ap"] for r in rs]); zh = zs([r["hs"] for r in rs]); zc = zs([r["cc"] - (b0 + b1 * math.log(r["s"])) for r in rs]); F[p] = [dict(a=r["a"], b=r["b"], za=x, zh=y, zc=z) for r, x, y, z in zip(rs, za, zh, zc)]; L = []; res = {}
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
    json.dump(res, open(os.path.join(HERE, "declared_score_test.json"), "w"), indent=1); open(os.path.join(HERE, "declared_score_test.txt"), "w").write("\n".join(L) + "\n")
