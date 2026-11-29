"""Do the assembly modules of complex I known from experiment appear as favoured intermediates in the exact PCJ calculation on 7ARC?
The model was built from the interfaces of the finished structure only; the modules (Q module, N module, early pairs) were not used.
For each module: its exact support (probability that an assembly tree contains it as an intermediate) under the size-derived weights and under
equal weights, and its rank among all connected subcomplexes with the same number of chains."""
import sys, os, csv, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
RR = next(d for d in (os.path.join(HERE, "..", x) for x in ("neural", "neural_rerun")) if os.path.exists(os.path.join(d, "common_v2.py"))); sys.path.insert(0, RR)
import numpy as np
from common_v2 import Problem
CSV = next(f for f in (os.path.join(HERE, "7arc_contacts_annotated.csv"), os.path.join(HERE, "..", "incomplete", "7arc_contacts_annotated.csv")) if os.path.exists(f))
rows = list(csv.DictReader(open(CSV))); name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
chains = sorted(name); idx = {name[c]: i for i, c in enumerate(chains)}; n = len(chains)
vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
for r in rows:
    i, j = idx[r["protein_a"]], idx[r["protein_b"]]; adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = float(np.clip((math.log1p(int(r["atom_pairs"])) - mean) / sd, -1.5, 1.5))
# human names: PSST NDUFS7, ND9 NDUFS3, ND7 NDUFS2, TYKY NDUFS8, B13 NDUFA5; 51 kDa NDUFV1, 24 kDa NDUFV2, 75 kDa NDUFS1, B8 NDUFA2;
# 18 kDa NDUFS4, 13 kDa NDUFS6, B17.2 NDUFA12, B14 NDUFA6, B14.5a NDUFA7, SDAP2 NDUFAB1, 39 kDa NDUFA9
MOD = {"Q module (NDUFS2, S3, S7, S8, A5)": ["ND7", "ND9", "PSST", "TYKY", "B13"],
       "Q core without NDUFA5 (S2, S3, S7, S8)": ["ND7", "ND9", "PSST", "TYKY"],
       "NDUFS2-NDUFS3": ["ND7", "ND9"], "NDUFS2-NDUFS3-NDUFA5": ["ND7", "ND9", "B13"], "NDUFS7-NDUFS8": ["PSST", "TYKY"],
       "N module core (NDUFV1, V2, S1, A2)": ["51 kDa", "24 kDa", "75 kDa", "B8"],
       "NDUFV1-NDUFV2": ["51 kDa", "24 kDa"], "NDUFV1-NDUFV2-NDUFS1": ["51 kDa", "24 kDa", "75 kDa"], "NDUFS1-NDUFA2": ["75 kDa", "B8"],
       "NDUFA6-NDUFAB1 (LYR protein with acyl carrier protein)": ["B14", "SDAP2"]}
out = {}
def conn(m):
    seen = m & -m; todo = [seen.bit_length() - 1]
    while todo:
        i = todo.pop()
        for j in range(n):
            if adj[i, j] and m >> j & 1 and not seen >> j & 1: seen |= 1 << j; todo.append(j)
    return seen == m
for label, P in (("size-derived weights", Problem(adj, W)), ("equal weights", Problem(adj, np.zeros_like(W)))):
    reach = {int(m): float(v) for m, v in P.exact_reach().items() if m != P.full}; out[label] = {}
    bysize = {}
    for m, v in reach.items():
        if bin(m).count("1") >= 2: bysize.setdefault(bin(m).count("1"), []).append(v)
    print("==", label, "| log Z", round(float(P.logZ[P.full]), 2))
    for k, members in MOD.items():
        m = sum(1 << idx[x] for x in members); assert conn(m), k
        v = reach.get(m, 0.0); pool = sorted(bysize[len(members)], reverse=True); rank = 1 + sum(x > v + 1e-12 for x in pool)
        out[label][k] = dict(support=v, rank=rank, of=len(pool), median=float(np.median(pool)), top=pool[0]); print(f"  {k:52s} support {v:.3f}  rank {rank:5d} of {len(pool):5d}  (median {np.median(pool):.4f}, highest {pool[0]:.3f})")
    # the most supported intermediates of 2 to 5 chains
    inv = {i: c for c, i in idx.items()}; out[label]["top"] = {}
    for s in (2, 3, 4, 5):
        best = sorted((m for m in reach if bin(m).count("1") == s), key=lambda m: -reach[m])[:5]
        out[label]["top"][s] = [(sorted(inv[i] for i in range(n) if m >> i & 1), reach[m]) for m in best]
        print("  top", s, " | ".join("+".join(a) + f" {v:.2f}" for a, v in out[label]["top"][s]))
json.dump(out, open(os.path.join(HERE, "modules_7arc.json"), "w"), indent=1)
