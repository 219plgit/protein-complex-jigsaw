"""Does the amino-acid composition of an interface say more about the order of assembly than its size?

Scores of an interface, fixed before the calculation (composition_features.json: residues in contact on both chains):
  buried surface                       the reference
  hot-spot fraction                    share of Trp, Tyr and Arg among the residues in contact (the residues that most often carry the
                                       binding energy of an interface; Bogan and Thorn 1998)
  apolar fraction                      share of residues other than Asp, Glu, Lys, Arg, His, Asn, Gln, Ser, Thr, Tyr (permanent interfaces
                                       are more hydrophobic than transient ones)
  uncharged fraction                   one minus the share of Asp, Glu and Lys
  surface x each of the three          size weighted by composition
  surface, identical chains first      interfaces between copies of one protein are taken before all others
Fractions do not depend on the size of the interface; counts would (Supplementary Section S7 of the article).
Methods: the pairwise and the subcomplex size rule and the most probable tree of PCJ with the join weight "time", each with every score.
Protocol.  For each method the score with the highest total on the 21 complexes of Peterson et al. is chosen (the first in the list
above when equal).  The choice is then read on the complexes that play no part in it: the four of Marsh et al. (independent_test.py),
RNA polymerase II and the half-proteasomes (large_test.py) and, for the size rules, complex I.  Sizes within 2% count as equal.

  python3 composition_test.py   ->  composition_test.json, composition_test.txt"""
import sys, os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, independent_test as I4, large_test as LT
from heldout_test import SETS
POLAR = {"ASP", "GLU", "LYS", "ARG", "HIS", "ASN", "GLN", "SER", "THR", "TYR"}; HOT = {"TRP", "TYR", "ARG"}; CH = {"ASP", "GLU", "LYS"}
def frac(comp, pick): n = sum(comp.values()); return sum(v for k, v in comp.items() if pick(k)) / n if n else 0.0
SCORES = {"buried surface": lambda s, f: s, "hot-spot fraction": lambda s, f: frac(f["residues"], lambda k: k in HOT), "apolar fraction": lambda s, f: frac(f["residues"], lambda k: k not in POLAR),
          "uncharged fraction": lambda s, f: 1 - frac(f["residues"], lambda k: k in CH), "surface x hot-spot fraction": lambda s, f: s * frac(f["residues"], lambda k: k in HOT),
          "surface x apolar fraction": lambda s, f: s * frac(f["residues"], lambda k: k not in POLAR), "surface x uncharged fraction": lambda s, f: s * (1 - frac(f["residues"], lambda k: k in CH)),
          "surface, identical chains first": lambda s, f: s + (1e6 if f["same_protein"] else 0.0)}
METHODS = ("pairwise size rule", "subcomplex size rule", "PCJ with time")
CAP = 2000; TOL = 0.02
def trees(method, ch, E):
    if method == "pairwise size rule": return B.pairwise_rule(ch, E, TOL)[:CAP]
    if method == "subcomplex size rule": return B.subcomplex_rule(ch, E, None, TOL)[:CAP]
    return B.pcj(ch, E, "time")[0][:CAP]

if __name__ == "__main__":
    F = json.load(open(os.path.join(HERE, "composition_features.json"))); L = []; res = {}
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
    json.dump(res, open(os.path.join(HERE, "composition_test.json"), "w"), indent=1); open(os.path.join(HERE, "composition_test.txt"), "w").write("\n".join(L) + "\n")
