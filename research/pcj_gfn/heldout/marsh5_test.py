"""A test of the assembly_score of pcjigsaw-contacts --descriptors on complexes that had no part in it.

The five remaining heteromers of Marsh et al. (2013, Cell 153:461, Table 1), first read after the importances of the descriptors had
been fixed in the package (importance_weighted_test.py).  Interfaces, buried surface and assembly_score: pcjigsaw-contacts
--descriptors on assembly 1 of each entry (marsh5_networks.json).  Reported subcomplexes, written down before the calculation, as
compositions (copies of a subunit are not distinguished), each counted once, as for set B (independent_test.py):
  1WBJ  tryptophan synthase, alpha2 beta2:                 beta2;  alpha beta2
  2F9Y  acetyl-CoA carboxylase carboxyltransferase, alpha2 beta2:   alpha beta
  1I7Q  anthranilate synthase, (alpha beta)2:               alpha beta
  3QGA  urease of Helicobacter mustelae, alpha12 beta12:    alpha9 beta9;  alpha6 beta6;  alpha3 beta3;  alpha beta
        (the four alpha3 beta3 units come apart one by one; within a unit only the subcomplexes that do not depend on which
        subunit is called alpha are used)
  3QXE  nitrile hydratase: assembly 1 holds one alpha and one beta chain, so there is no order to predict; not used.
Methods: the pairwise and the subcomplex size rule, and the most probable tree of PCJ with the join weight "time", each with buried
surface and with assembly_score.  PCJ is exact on the complexes of four chains; 3QGA (24 chains) is beyond the exact calculation and is
scored with the size rules only.  Sizes within 2% count as equal.

  python3 marsh5_test.py   ->  marsh5_test.json, marsh5_test.txt"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, composition_test as CT
REPORTED = {"1WBJ": [dict(b=2), dict(a=1, b=2)], "2F9Y": [dict(a=1, b=1)], "1I7Q": [dict(a=1, b=1)], "3QGA": [dict(a=9, b=9), dict(a=6, b=6), dict(a=3, b=3), dict(a=1, b=1)]}
ALPHA = {"1WBJ": lambda n, r: "ALPHA" in n.upper(), "2F9Y": lambda n, r: r > 280, "1I7Q": lambda n, r: r > 300, "3QGA": lambda n, r: r > 400}

def score(tree, reported, kind):
    free = [frozenset(c) for c in B.clusters_of(tree)]; hit = 0
    for spec in reported:
        want = sorted(k for k, q in spec.items() for _ in range(q))
        for c in free:
            if sorted(kind[x] for x in c) == want: free.remove(c); hit += 1; break
    return hit

if __name__ == "__main__":
    net = json.load(open(os.path.join(HERE, "marsh5_networks.json"))); L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; tot = {}
    out(f"{'':6s}{'chains':>7s}{'reported':>9s}   " + "".join(f"{m + ', ' + s:>40s}" for m in CT.METHODS for s in ("surface", "assembly_score")))
    for pdb, rep in REPORTED.items():
        d = net[pdb]; ch = list(d["chains"]); kind = {c: ("a" if ALPHA[pdb](v["name"], v["residues"]) else "b") for c, v in d["chains"].items()}; assert sorted(kind.values()).count("a") == len(ch) // 2
        row = {}
        for m in CT.METHODS:
            for col in ("buried_surface", "assembly_score"):
                if m == "PCJ with time" and len(ch) > 20: row[(m, col)] = None; continue
                ts = CT.trees(m, ch, [(e["a"], e["b"], e[col]) for e in d["interfaces"]]); row[(m, col)] = sum(score(t, rep, kind) for t in ts) / len(ts)
        res[pdb] = dict(chains=len(ch), interfaces=len(d["interfaces"]), reported=len(rep), recovered={f"{m}, {c}": v for (m, c), v in row.items()})
        out(f"{pdb:6s}{len(ch):>7d}{len(rep):>9d}   " + "".join(f"{('%.2f' % v) if v is not None else 'beyond exact':>40s}" for v in row.values()))
        for k, v in row.items():
            if v is not None: tot[k] = tot.get(k, 0.0) + v
    res["totals"] = {f"{m}, {c}": v for (m, c), v in tot.items()}; res["reported_size_rules"] = sum(len(r) for r in REPORTED.values()); res["reported_PCJ"] = sum(len(r) for p, r in REPORTED.items() if len(net[p]["chains"]) <= 20)
    out(f"{'total':6s}{'':>7s}{res['reported_size_rules']:>9d}   " + "".join(f"{tot[k]:>40.2f}" for k in tot) + f"   (PCJ: of {res['reported_PCJ']})")
    json.dump(res, open(os.path.join(HERE, "marsh5_test.json"), "w"), indent=1); open(os.path.join(HERE, "marsh5_test.txt"), "w").write("\n".join(L) + "\n")
