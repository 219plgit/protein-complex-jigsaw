"""Do interface scores rank experimentally reported intermediates above other allowed subcomplexes of the same size more often
than uniform tree weights do?  Ten held-out complexes (none used in the nine-complex pilot).

Rule, fixed before the calculation.  Interfaces: heavy atoms within 5 A, at least three residues in contact on each chain
(pcjigsaw.contacts); score = number of atom pairs.  For each reported intermediate, every connected set of chains with the
reported composition is taken (copies of one subunit are not distinguished), unless the report names a particular arrangement.
Its percentile is the share of allowed subcomplexes of the same size with a lower exact support, plus half of those with the
same support.  Per complex, the percentiles are averaged over the reported intermediates, with scores and with uniform weights.
Summary: sign test over the complexes; set A (assembly order from experiment, Peterson et al. 2018) and set B (subcomplexes from
mass spectrometry or solution disruption, Marsh et al. 2013) apart.

  python3 heldout_test.py networks.json  ->  heldout_test.json   (networks.json: the interface tables written by extract.py)
"""
import sys, os, json, itertools, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, _Engine

# complex: (file, set, chains used, {chain: kind of subunit}, reported intermediates as compositions or explicit lists of chain sets)
def kinds(**kw): return {c: k for k, cs in kw.items() for c in cs}
SETS = {
 "1S5B": ("1S5B.cif", "A", None, kinds(A=["A"], B=["D", "E", "F", "G", "H"]), [("B2", dict(B=2)), ("B3", dict(B=3)), ("A B3", dict(A=1, B=3)), ("A B4", dict(A=1, B=4))]),
 "3VYT": ("3VYT-assembly1.cif", "A", None, kinds(C=["A", "A-2"], D=["B", "B-2"], E=["C", "C-2"]), [("HypC HypD", dict(C=1, D=1)), ("HypE2", dict(E=2)), ("HypC HypD HypE2", dict(C=1, D=1, E=2))]),
 "4HI0": ("4HI0.cif", "A", None, kinds(F=["A", "C"], H=["B", "D"], G=["E", "F"]), [("UreF UreH", dict(F=1, H=1)), ("UreG2", dict(G=2)), ("UreF2 UreH2", dict(F=2, H=2))]),
 "4IGC": ("4IGC.cif", "A", ["A", "B", "C", "D", "E", "X"], None, [("alpha2", ["AB"]), ("alpha2 beta", ["ABC"]), ("beta' omega", ["DE"]), ("alpha2 beta beta' omega", ["ABCDE"])]),
 "3UKU": ("3UKU.cif", "A", None, None, [("ARPC1 ARPC5", ["CG"]), ("ARPC2 ARPC4", ["DF"]), ("Arp3 ARPC1 ARPC2 ARPC4 ARPC5", ["ACDFG"])]),
 "4GWP": ("4GWP.cif", "A", None, None, [("Med11 Med17 Med22", ["ABD"]), ("Med11 Med17 Med8 Med22 Med6", ["ABCDG"]), ("Med18 Med20", ["EF"])]),
 "1BXR": ("1BXR.cif", "B", None, kinds(a=["A", "C", "E", "G"], b=["B", "D", "F", "H"]), [("alpha beta", dict(a=1, b=1)), ("alpha2 beta2", dict(a=2, b=2)), ("alpha3 beta3", dict(a=3, b=3))]),
 "1KRA": ("1KRA-assembly1.cif", "B", None, kinds(g=["A", "A-2", "A-3"], b=["B", "B-2", "B-3"], a=["C", "C-2", "C-3"]),
          [("alpha3 beta2 gamma3", dict(a=3, b=2, g=3)), ("alpha3 beta gamma3", dict(a=3, b=1, g=3)), ("alpha3 gamma3", dict(a=3, g=3)), ("alpha2 beta gamma3", dict(a=2, b=1, g=3)), ("gamma3", dict(g=3)), ("alpha2", dict(a=2))]),
 "2NS1": ("2NS1-assembly1.cif", "B", None, kinds(A=["A", "A-2", "A-3"], G=["B", "B-2", "B-3"]), [("AmtB3", dict(A=3)), ("GlnK3", dict(G=3))]),
 "1D09": ("1D09-assembly1.cif", "B", None, kinds(C=["A", "A-2", "A-3", "C", "C-2", "C-3"], R=["B", "B-2", "B-3", "D", "D-2", "D-3"]),
          [("C3 (catalytic trimer)", [["A", "A-2", "A-3"], ["C", "C-2", "C-3"]]), ("C6 R4 (one regulatory dimer lost)", "minus R2"), ("R2 (regulatory dimer)", [["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"]])]),
}

def run(net):
    out = {}
    for pdb, (f, which, use, kind, reported) in SETS.items():
        d = net[f]; chains = [c for c in d["chains"] if use is None or c in use]
        E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in chains and e["b"] in chains]
        mw = Model(chains, [(a, b) for a, b, _ in E], scores={frozenset((a, b)): s for a, b, s in E}); mu = Model(chains, [(a, b) for a, b, _ in E])
        ew, eu = _Engine(mw), _Engine(mu); sw, su = ew.all_supports(), eu.all_supports(); n = len(chains)
        W = {m: (v[1] if v[1] is not None else v[0]) for m, v in sw.items()}; U = {m: v[0] for m, v in su.items()}
        by_size = {}
        for m in U: by_size.setdefault(bin(m).count("1"), []).append(m)
        def pct(S, m):
            alt = by_size[bin(m).count("1")]; lo = sum(1 for x in alt if S[x] < S[m] - 1e-12); eq = sum(1 for x in alt if abs(S[x] - S[m]) <= 1e-12)
            return (lo + 0.5 * eq) / len(alt), 1 + sum(1 for x in alt if S[x] > S[m] + 1e-12), len(alt)
        rows = []
        for label, spec in reported:
            if spec == "minus R2": sets = [[c for c in chains if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
            elif isinstance(spec, dict):
                pools = [itertools.combinations([c for c in chains if kind[c] == k], q) for k, q in spec.items()]
                sets = [sum((list(p) for p in combo), []) for combo in itertools.product(*pools)]
            else: sets = [list(x) for x in spec]
            masks = [ew.mask(s) for s in sets]; masks = [m for m in masks if m in U]            # connected, hence allowed
            if not masks: rows.append(dict(intermediate=label, copies=0)); continue
            pw = [pct(W, m) for m in masks]; pu = [pct(U, m) for m in masks]
            rows.append(dict(intermediate=label, size=bin(masks[0]).count("1"), copies=len(masks), alternatives_of_this_size=pw[0][2],
                             percentile_scores=sum(p[0] for p in pw) / len(pw), percentile_uniform=sum(p[0] for p in pu) / len(pu),
                             best_rank_scores=min(p[1] for p in pw), best_rank_uniform=min(p[1] for p in pu)))
        ok = [r for r in rows if r["copies"]]
        ps = sum(r["percentile_scores"] for r in ok) / len(ok); pu_ = sum(r["percentile_uniform"] for r in ok) / len(ok)
        loops = len(E) - n + 1
        out[pdb] = dict(set=which, chains=n, interfaces=len(E), independent_loops=loops, assembly_trees=eu.modular()["F"][eu.full], allowed_subcomplexes=len(U), intermediates=rows,
                        mean_percentile_scores=ps, mean_percentile_uniform=pu_, scores_better=bool(ps > pu_ + 1e-9), uniform_better=bool(pu_ > ps + 1e-9))
    def summary(keys):
        w = sum(out[k]["scores_better"] for k in keys); l = sum(out[k]["uniform_better"] for k in keys); n = w + l
        p = sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= math.comb(n, w)) / 2 ** n if n else 1.0   # two-sided sign test
        rows = [r for k in keys for r in out[k]["intermediates"] if r["copies"]]
        return dict(complexes=len(keys), scores_better=w, uniform_better=l, ties=len(keys) - n, sign_test_two_sided_p=p, intermediates=len(rows),
                    intermediates_scores_better=sum(r["percentile_scores"] > r["percentile_uniform"] + 1e-9 for r in rows), intermediates_uniform_better=sum(r["percentile_uniform"] > r["percentile_scores"] + 1e-9 for r in rows),
                    mean_percentile_scores=sum(out[k]["mean_percentile_scores"] for k in keys) / len(keys), mean_percentile_uniform=sum(out[k]["mean_percentile_uniform"] for k in keys) / len(keys))
    A = [k for k in out if out[k]["set"] == "A"]; B = [k for k in out if out[k]["set"] == "B"]
    return dict(complexes=out, summary=dict(set_A=summary(A), set_B=summary(B), all=summary(A + B)))

if __name__ == "__main__":
    net = json.load(open(sys.argv[1])); r = run(net); json.dump(r, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "heldout_test.json"), "w"), indent=1)
    for k, v in r["complexes"].items():
        print(f"{k} set {v['set']}: {v['chains']} chains, {v['interfaces']} interfaces, {v['independent_loops']} loops, {v['assembly_trees']} trees; mean percentile scores {v['mean_percentile_scores']:.3f} uniform {v['mean_percentile_uniform']:.3f}  {'SCORES' if v['scores_better'] else 'UNIFORM' if v['uniform_better'] else 'tie'}")
        for x in v["intermediates"]:
            if x["copies"]: print(f"      {x['intermediate']:36s} size {x['size']} copies {x['copies']} of {x['alternatives_of_this_size']:4d}: percentile {x['percentile_scores']:.3f} vs {x['percentile_uniform']:.3f}; best rank {x['best_rank_scores']} vs {x['best_rank_uniform']}")
            else: print(f"      {x['intermediate']:36s} not connected in this structure")
    for k, v in r["summary"].items(): print(k, v)
