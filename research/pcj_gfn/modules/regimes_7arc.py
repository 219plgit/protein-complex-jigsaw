"""Two regimes of the same calculation on 7ARC, read against the assembly modules of complex I known from experiment.

Regime 1: no weights (every assembly tree counts the same).  Regime 2: weights from the interfaces, either one measure (atom pairs,
buried surface) or an ensemble of descriptors (the fixed importances of pcjigsaw-contacts --descriptors, and the weights learned in
../heldout/learned_join_weight.py), with the weighting of the manuscript or with the weighting with time.
A descriptor or an ensemble is a hypothesis about what orders assembly; the test is whether it raises the support of the modules
known from experiment above the regime without weights.  7ARC and complex I had no part in choosing or learning the weights.
For each regime: log Z, and the exact support and rank of the N module core among the 621 connected subcomplexes of four chains
and of the Q module among the 1,604 of five chains.
Scores: ../neural/learned_7arc.json (written by ../neural/learned_scores_7arc.py).

  python3 regimes_7arc.py   ->  regimes_7arc.json, regimes_7arc.txt"""
import sys, os, csv, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); N_ = os.path.join(HERE, "..", "neural"); sys.path.insert(0, N_)
import numpy as np
from common_v2 import Problem
rows = list(csv.DictReader(open(os.path.join(HERE, "7arc_contacts_annotated.csv")))); name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
chains = sorted(name); idx = {c: i for i, c in enumerate(chains)}; byname = {name[c]: idx[c] for c in chains}; n = len(chains); S = json.load(open(os.path.join(N_, "learned_7arc.json")))
def problem(score, jw):
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    if score is not None: vals = np.array([math.log1p(score(r)) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
    for k, r in enumerate(rows):
        i, j = idx[r["chain_a"]], idx[r["chain_b"]]; adj[i, j] = adj[j, i] = 1
        if score is not None: W[i, j] = W[j, i] = float(np.clip((vals[k] - mean) / sd, -1.5, 1.5))
    return Problem(adj, W, jw)
key = lambda r, d: d[r["chain_a"] + "+" + r["chain_b"]] if r["chain_a"] + "+" + r["chain_b"] in d else d[r["chain_b"] + "+" + r["chain_a"]]
REG = [("no weights", None, "interfaces"), ("atom pairs, weighting of the manuscript", lambda r: int(r["atom_pairs"]), "interfaces"), ("atom pairs, weighting with time", lambda r: int(r["atom_pairs"]), "time"),
       ("buried surface, weighting with time", lambda r: key(r, S["buried_surface"]), "time"), ("ensemble with fixed importances, weighting with time", lambda r: key(r, S["fixed_scores"]), "time"),
       ("ensemble with learned weights, weighting with time", lambda r: key(r, S["scores"]), "time")]
MOD = {"N module core": ["51 kDa", "24 kDa", "75 kDa", "B8"], "Q module": ["ND7", "ND9", "PSST", "TYKY", "B13"], "Q core without NDUFA5": ["ND7", "ND9", "PSST", "TYKY"]}
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}
    out(f"{'regime':56s} {'log Z':>8s}   " + "   ".join(f"{k + ': support, rank':>34s}" for k in MOD))
    for label, score, jw in REG:
        P = problem(score, jw); reach = {int(m): float(v) for m, v in P.exact_reach().items() if m != P.full}; by = {}
        for m, v in reach.items(): by.setdefault(bin(m).count("1"), []).append(v)
        row = dict(logZ=float(P.logZ[P.full]))
        for k, members in MOD.items():
            m = sum(1 << byname[x] for x in members); v = reach.get(m, 0.0); pool = by[len(members)]; row[k] = dict(support=v, rank=1 + sum(x > v + 1e-12 for x in pool), of=len(pool))
        res[label] = row; out(f"{label:56s} {row['logZ']:8.3f}   " + "   ".join(f"{row[k]['support']:10.3f}, {row[k]['rank']:5d} of {row[k]['of']:5d}      " for k in MOD))
    json.dump(res, open(os.path.join(HERE, "regimes_7arc.json"), "w"), indent=1); open(os.path.join(HERE, "regimes_7arc.txt"), "w").write("\n".join(L) + "\n")
