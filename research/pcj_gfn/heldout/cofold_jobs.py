"""A list of subcomplexes to predict by co-folding (AlphaFold 3, Boltz or similar), chosen with the exact calculation.

For the complexes of six or seven chains among the 25 with reported subcomplexes: every pair of chains in contact, the three
best-supported triples, and every reported subcomplex of up to four chains.  Copies of one protein are not distinguished: one
representative is listed for each composition (the copy set with the highest support).  Support: the share of the weighted assembly
trees that contain the subcomplex, exact, with buried surface as the score and the join weight "time".
The predictions are not part of this package.  What to compare once they are made: the interface confidence of each predicted
subcomplex (ipTM or the like) against its support, and against whether it is reported from experiment; a pair predicted alone and
again with a third chain present shows a dependence through conformation.

  python3 cofold_jobs.py   ->  cofold_jobs.csv, cofold_jobs.json  (needs PyTorch, for the exact supports)"""
import os, sys, json, csv, itertools, warnings
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); warnings.filterwarnings("ignore")
import importance_weighted_test as W, benchmark_test as B, learned_join_weight as LJ
from heldout_test import SETS
if __name__ == "__main__":
    line, imp = W.learn(list(W.cases)); rows = []; summary = {}
    for p, c in W.cases.items():
        ch = c["ch"]
        if not 6 <= len(ch) <= 7: continue
        kind = SETS[p][3] if p in LJ.IND else B.KIND.get(p, {x: x for x in ch}); C = LJ.Complex(p).features(line); u = C.u(torch.log(torch.tensor([x["s"] for x in c["I"]])))
        b = torch.zeros(len(C.order), requires_grad=True); g = torch.autograd.grad(C.logZ(u, b)[C.full], b)[0]; sup = {m: float(g[i]) for m, i in C.pos.items()}
        name = lambda m: [ch[i] for i in range(len(ch)) if m >> i & 1]; comp = lambda m: tuple(sorted(kind[x] for x in name(m))); rep = {tuple(sorted(kind[x] for x in t)) for t in c["sets"]}; best = {}
        for m, v in sup.items():
            k = bin(m).count("1")
            if 2 <= k <= 4 and (comp(m) not in best or v > best[comp(m)][1]): best[comp(m)] = (m, v)
        pairs = [(cp, m, v) for cp, (m, v) in best.items() if len(cp) == 2]; tri = sorted([(cp, m, v) for cp, (m, v) in best.items() if len(cp) == 3], key=lambda t: -t[2])[:3]
        more = [(cp, m, v) for cp, (m, v) in best.items() if len(cp) in (3, 4) and cp in rep and (cp, m, v) not in tri]; bs = {frozenset((x["a"], x["b"])): x["s"] for x in c["I"]}
        for why, items in (("pair in contact", pairs), ("best-supported triple", tri), ("reported subcomplex", more)):
            for cp, m, v in sorted(items, key=lambda t: -t[2]):
                nm = name(m); rows.append(dict(complex=p, chains_in_complex=len(ch), subcomplex="+".join(nm), composition="+".join(cp), size=len(nm), listed_as=why, reported_from_experiment="yes" if cp in rep else "no", exact_support=round(v, 4),
                                               buried_surface_A2=round(bs[frozenset(nm)], 0) if len(nm) == 2 else ""))
        summary[p] = dict(chains=len(ch), pairs=len(pairs), triples=len(tri), reported_further=len(more))
    with open(os.path.join(HERE, "cofold_jobs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(jobs=len(rows), per_complex=summary), open(os.path.join(HERE, "cofold_jobs.json"), "w"), indent=1); print(len(rows), "subcomplexes to predict;", summary)
