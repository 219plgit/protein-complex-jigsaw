"""The last join in the exact model of 7ARC: which chain or module is added last, and how often the N module core and the Q module are still apart at that step."""
import sys, os, csv, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
RR = next(d for d in (os.path.join(HERE, "..", x) for x in ("neural", "neural_rerun")) if os.path.exists(os.path.join(d, "common_v2.py"))); sys.path.insert(0, RR)
import numpy as np
from common_v2 import Problem
CSV = next(f for f in (os.path.join(HERE, "7arc_contacts_annotated.csv"), os.path.join(HERE, "..", "incomplete", "7arc_contacts_annotated.csv")) if os.path.exists(f))
rows = list(csv.DictReader(open(CSV))); name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
chains = sorted(name); idx = {name[c]: i for i, c in enumerate(chains)}; inv = {i: c for c, i in idx.items()}; n = len(chains)
vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
for r in rows:
    i, j = idx[r["protein_a"]], idx[r["protein_b"]]; adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = float(np.clip((math.log1p(int(r["atom_pairs"])) - mean) / sd, -1.5, 1.5))
mk = lambda L: sum(1 << idx[x] for x in L)
N = mk(["51 kDa", "24 kDa", "75 kDa", "B8"]); Q = mk(["ND7", "ND9", "PSST", "TYKY", "B13"]); out = {}
for label, P in (("size-derived weights", Problem(adj, W)), ("equal weights", Problem(adj, np.zeros_like(W)))):
    A, B, _, p = P.states[P.full]; A = A.tolist(); B = B.tolist(); p = p.tolist()
    single = {}; sep = 0.0; nside = 0.0
    for a, b, pr in zip(A, B, p):
        for x, y in ((a, b), (b, a)):
            if x & (x - 1) == 0: single[inv[x.bit_length() - 1]] = single.get(inv[x.bit_length() - 1], 0.0) + pr
            if x & N == N and y & Q == Q: sep += pr
    # expected size of the smaller part at the last join, and probability that it is a single chain
    out[label] = dict(last_single=single, p_single=sum(single.values()), N_and_Q_apart_at_last_join=sep)
    print("==", label, "| last join adds one chain with probability", round(sum(single.values()), 3), "| N core and Q module on opposite sides of the last join:", round(sep, 4))
    print("   last single chain:", ", ".join(f"{k} {v:.3f}" for k, v in sorted(single.items(), key=lambda kv: -kv[1])))
json.dump(out, open(os.path.join(HERE, "last_join.json"), "w"), indent=1)
