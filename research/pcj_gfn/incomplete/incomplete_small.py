"""Incomplete evidence on the nine complexes of the structure-only pilot, and the citrate synthase homodimer 1AJ8 as a control.
For each complex: interface network from the coordinates (5 A, at least three residue pairs), number of assembly trees, and the
effect of removing each accepted interface in turn (all trees equally likely, so only the position of the interface counts)."""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
RR = next((d for d in (os.path.join(HERE, "..", x) for x in ("neural", "neural_rerun")) if os.path.exists(os.path.join(d, "common_v2.py"))), None)
if RR is None: sys.exit("common_v2.py not found: keep this folder next to the folder neural/ of the archive")
if len(sys.argv) < 2: sys.exit("usage: python incomplete_small.py DIR   (DIR holds <PDB>-assembly1.cif)")
sys.path.insert(0, RR); sys.path.insert(0, HERE)
import numpy as np
from common_v2 import Problem
from contacts import chains, interfaces
D = sys.argv[1]; EXPECT = {"1A0R": 2, "1IKN": 3, "1VCB": 2, "2AZE": 3, "2E9X": 15, "1KF6": 12, "2BQ1": 5, "2QSP": 15, "3FH6": 12}
def trees(names, edges):
    n = len(names); ix = {c: i for i, c in enumerate(names)}; adj = np.zeros((n, n), dtype=np.float32)
    for e in edges: adj[ix[e["a"]], ix[e["b"]]] = adj[ix[e["b"]], ix[e["a"]]] = 1
    seen = {0}; todo = [0]
    while todo:
        i = todo.pop()
        for j in range(n):
            if adj[i, j] and j not in seen: seen.add(j); todo.append(j)
    if len(seen) < n: return 0, {}
    P = Problem(adj, 0 * adj); r = P.exact_reach(); return int(round(math.exp(P.logZ[P.full]))), {int(m): float(v) for m, v in r.items() if m != P.full}
out = {}
for pdb in list(EXPECT) + ["1AJ8"]:
    f = os.path.join(D, pdb + "-assembly1.cif"); ch = chains(f)
    if pdb == "2BQ1": ch = type(ch)((k, v) for k, v in ch.items() if k in ("E", "F", "I", "J")) or ch
    names, E = interfaces(ch); acc = [e for e in E if e["accepted"]]; t0, r0 = trees(names, acc); rec = dict(chains=names, residues={k: len({a[0] for a in v}) for k, v in ch.items()}, interfaces=E, trees=t0, expected=EXPECT.get(pdb), removals=[])
    for e in acc:
        t, r = trees(names, [x for x in acc if x is not e]); keys = set(r0) | set(r)
        rec["removals"].append(dict(interface=e["a"] + "-" + e["b"], atom_pairs=e["atom_pairs"], residue_pairs=e["residue_pairs"], essential=t == 0, trees_left=t,
                                    support_shift=(0.5 * sum(abs(r0.get(m, 0) - r.get(m, 0)) for m in keys) / max(sum(r0.values()), 1e-9)) if t else None))
    out[pdb] = rec
    print(pdb, "chains", names, "interfaces", len(acc), "(+%d rejected)" % (len(E) - len(acc)), "trees", t0, "expected", EXPECT.get(pdb), "| " + "; ".join(f"{x['interface']} {x['atom_pairs']}: " + ("ESSENTIAL" if x["essential"] else f"{x['trees_left']} trees") for x in rec["removals"]))
json.dump(out, open(os.path.join(HERE, "incomplete_small.json"), "w"), indent=1)
