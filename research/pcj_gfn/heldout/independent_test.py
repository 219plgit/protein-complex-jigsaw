"""The comparison of benchmark_test.py on complexes that played no part in the choice of the join weight "time".

Four heteromers of Marsh et al. (2013, Cell 153:461) with subcomplexes reported from mass spectrometry or from the literature:
carbamoyl phosphate synthase (1BXR), urease of K. aerogenes (1KRA), AmtB-GlnK (2NS1) and aspartate transcarbamoylase (1D09).
The reported subcomplexes are those of heldout_test.py (set B); the scoring is that of benchmark_test.py: a method predicts one
assembly tree, and a reported subcomplex is recovered when it is one of the subcomplexes of the tree; with several equally good
trees the score is the mean over them (at most CAP trees).  Some reported subcomplexes of 1KRA lie on parallel pathways, so no
single tree holds all six.
Interfaces: pcjigsaw-contacts --buried-surface on the structure files (heavy atoms within 5 A, at least three residues in contact
on each chain); size = atom pairs, or the buried surface of the two chains.  For buried surface, sizes within 2% of the largest
are taken as equal by the size rules, as in benchmark_test.py.  The subcomplex rule sums the sizes of the interfaces between two
subcomplexes (the rule of pcjigsaw-analyse --size-rule subcomplex).

  python3 independent_test.py   ->  independent_test.json, independent_test.txt"""
import sys, os, json, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B
from heldout_test import SETS
CAP = 3000; SAMPLES = 20000

def score(clusters, reported, kind, chains):
    free = list(clusters); hit = 0
    for label, spec in reported:
        if spec == "minus R2": alts = [frozenset(c for c in chains if c not in p) for p in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]; test = lambda c: c in alts
        elif isinstance(spec, dict): want = sorted(k for k, q in spec.items() for _ in range(q)); test = lambda c: sorted(kind[x] for x in c) == want
        else: alts = [frozenset(x) for x in spec]; test = lambda c: c in alts
        for c in free:
            if test(c): free.remove(c); hit += 1; break
    return hit

if __name__ == "__main__":
    net = json.load(open(os.path.join(HERE, "independent_networks.json"))); res = {}; lines = []; rng = random.Random(1)
    M = ["pairwise size rule", "subcomplex size rule", "PCJ, most probable", "PCJ with time, most probable", "PCJ, expected", "PCJ with time, expected", "uniform, expected"]
    for col, tol in (("atom_pairs", 0.0), ("buried_surface", 0.02)):
        rows = {}
        for pdb, d in net.items():
            chains = d["chains"]; E = [(e["a"], e["b"], e[col]) for e in d["interfaces"]]; _, _, _, kind, reported = SETS[pdb]
            mean = lambda ts: sum(score(B.clusters_of(t), reported, kind, chains) for t in ts) / len(ts)
            opt, draw, trees, loops = B.pcj(chains, E); optT, drawT, _, _ = B.pcj(chains, E, "time")
            pw = B.pairwise_rule(chains, E, tol)[:CAP]; sr = B.subcomplex_rule(chains, E, None, tol)[:CAP]
            r = dict(chains=len(chains), interfaces=len(E), independent_loops=loops, assembly_trees=trees, reported=len(reported))
            r["recovered"] = {M[0]: mean(pw), M[1]: mean(sr), M[2]: mean(opt[:CAP]), M[3]: mean(optT[:CAP]),
                              M[4]: mean([draw(True, rng) for _ in range(SAMPLES)]), M[5]: mean([drawT(True, rng) for _ in range(SAMPLES)]), M[6]: mean([draw(False, rng) for _ in range(SAMPLES)])}
            r["trees_of_the_method"] = {M[0]: len(pw), M[1]: len(sr), M[2]: len(opt[:CAP]), M[3]: len(optT[:CAP])}; rows[pdb] = r
        tot = {m: sum(r["recovered"][m] for r in rows.values()) for m in M}; res[col] = dict(complexes=rows, totals=tot, reported=sum(r["reported"] for r in rows.values()))
        lines.append(f"== interface size and score: {col}"); lines.append(f"{'':6s}" + "".join(f"{m[:26]:>28s}" for m in M))
        for pdb, r in rows.items(): lines.append(f"{pdb:6s}" + "".join(f"{r['recovered'][m]:>25.2f}/{r['reported']:<2d}" for m in M) + f"   loops {r['independent_loops']} trees {r['assembly_trees']}")
        lines.append("total " + "".join(f"{tot[m]:>25.2f}/{res[col]['reported']:<2d}" for m in M)); lines.append("")
    json.dump(res, open(os.path.join(HERE, "independent_test.json"), "w"), indent=1); open(os.path.join(HERE, "independent_test.txt"), "w").write("\n".join(lines)); print("\n".join(lines))
