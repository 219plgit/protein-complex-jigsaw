"""Two signs of folding together, for cofold_test.py.  The 25 complexes with reported subcomplexes; heavy atoms of protein residues.

For each interface between chains A and B:
  pair_free     the share of 200 directions along which the two chains, taken alone, can be pulled apart in a straight line: the
                C-alpha atoms of A moved along the direction (steps of 1.5 A up to 75 A) stay 3 A clear of every heavy atom of B, and
                the C-alpha atoms of B, moved the other way, of every heavy atom of A.  0 = the two chains are interlocked: they
                cannot have met as two folded bodies and must have folded together.
  pos_a, pos_b  the mean position along the chain (0 = N-terminus, 1 = C-terminus, counted over the residues present in the
                structure) of the residues of A, and of B, within 5 A of the partner.
  python3 cofold_features.py STRUCTURES_DIR   ->  cofold_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
N = 200; k = np.arange(N) + 0.5; phi = np.arccos(1 - 2 * k / N); th = np.pi * (1 + 5 ** 0.5) * k
DIRS = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1); STEPS = np.arange(1.5, 75.01, 1.5)
def blocked(ca, tree, d):
    P = (ca[None, :, :] + STEPS[:, None, None] * d[None, None, :]).reshape(-1, 3); return np.isfinite(tree.query(P, k=1, distance_upper_bound=3.0)[0]).any()
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); A = {}
        for c in {c for p in pairs for c in p}:
            res = [r for r in model[c] if r.id[0] == " "]; at = [(x.coord, i) for i, r in enumerate(res) for x in r if (x.element or "").upper() not in ("H", "D")]
            X = np.array([q[0] for q in at], float); A[c] = dict(X=X, R=np.array([q[1] for q in at]), n=len(res), ca=np.array([r["CA"].coord for r in res if "CA" in r], float), tree=cKDTree(X))
        rows = []
        for a, b in pairs:
            free = sum(1 for d in DIRS if not blocked(A[a]["ca"], A[b]["tree"], d) and not blocked(A[b]["ca"], A[a]["tree"], -d)) / N
            near = A[a]["tree"].query_ball_tree(A[b]["tree"], 5.0); ia = sorted({int(A[a]["R"][i]) for i, js in enumerate(near) if js}); ib = sorted({int(A[b]["R"][j]) for js in near for j in js})
            rows.append(dict(a=a, b=b, pair_free=free, pos_a=float(np.mean(ia)) / max(1, A[a]["n"] - 1), pos_b=float(np.mean(ib)) / max(1, A[b]["n"] - 1), residues_a=A[a]["n"], residues_b=A[b]["n"]))
        out[pdb] = rows; print(pdb, len(rows), "interfaces; interlocked pairs", sum(r["pair_free"] == 0 for r in rows), flush=True)
    json.dump(out, open(os.path.join(HERE, "cofold_features.json"), "w"))
