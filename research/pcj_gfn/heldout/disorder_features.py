"""Disordered regions of the chains, for disorder_test.py.  The 25 complexes with reported subcomplexes.

For each chain, from the deposited sequence (_entity_poly) and the residues present in the structure:
  missing          the share of the deposited residues that are not in the structure (disordered also in the complex);
  unfolded         the share of residues in segments predicted to be unfolded when the chain is alone, by FoldIndex (Prilusky et al.
                   2005, Bioinformatics 21:3435): 2.785 <H> - |<R>| - 1.151 < 0 over a window of 51 residues, with <H> the mean
                   Kyte-Doolittle hydropathy scaled to 0-1 and <R> the mean net charge.
For each interface, on each chain: the residues within 5 A of the partner, and the share of them that lie in segments predicted
unfolded (ordered in the complex, predicted disordered alone: residues that fold on binding).
  python3 disorder_features.py STRUCTURES_DIR   ->  disorder_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
def foldindex(seq, w=51):
    h = np.array([(KD.get(a, -0.4) + 4.5) / 9.0 for a in seq]); r = np.array([1.0 if a in "KR" else -1.0 if a in "DE" else 0.0 for a in seq]); n = len(seq); out = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - w // 2), min(n, i + w // 2 + 1); out[i] = 2.785 * h[lo:hi].mean() - abs(r[lo:hi].mean()) - 1.151
    return out
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], list(d["chains"]), [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        m = MMCIF2Dict(os.path.join(sdir, f)); L = lambda k: m[k] if isinstance(m[k], list) else [m[k]]; seq = {}
        for strands, s in zip(L("_entity_poly.pdbx_strand_id"), L("_entity_poly.pdbx_seq_one_letter_code_can")):
            for c in strands.split(","): seq[c.strip()] = s.replace("\n", "").replace(" ", "")
        X = {c: [] for c in chains}; R = {c: [] for c in chains}; mod = L("_atom_site.pdbx_PDB_model_num"); first = mod[0]
        for g, c, sid, el, x, y, z, mn in zip(L("_atom_site.group_PDB"), L("_atom_site.auth_asym_id"), L("_atom_site.label_seq_id"), L("_atom_site.type_symbol"), L("_atom_site.Cartn_x"), L("_atom_site.Cartn_y"), L("_atom_site.Cartn_z"), mod):
            if g == "ATOM" and c in X and mn == first and el not in ("H", "D") and sid not in (".", "?"): X[c].append((float(x), float(y), float(z))); R[c].append(int(sid) - 1)
        ch = {}
        for c in chains:
            fi = foldindex(seq[c]); obs = set(R[c]); ch[c] = dict(residues=len(seq[c]), observed=len(obs), missing=1 - len(obs) / len(seq[c]), unfolded=float((fi < 0).mean()), fi=fi); X[c] = np.array(X[c]); R[c] = np.array(R[c])
        rows = []
        for a, b in pairs:
            near = cKDTree(X[a]).query_ball_tree(cKDTree(X[b]), 5.0); ia = sorted({int(R[a][i]) for i, js in enumerate(near) if js}); ib = sorted({int(R[b][j]) for js in near for j in js})
            rows.append(dict(a=a, b=b, interface_a=len(ia), interface_b=len(ib), unfolded_a=float(np.mean([ch[a]["fi"][i] < 0 for i in ia])) if ia else 0.0, unfolded_b=float(np.mean([ch[b]["fi"][i] < 0 for i in ib])) if ib else 0.0))
        out[pdb] = dict(chains={c: {k: v for k, v in d.items() if k != "fi"} for c, d in ch.items()}, interfaces=rows)
        print(pdb, "chains", len(chains), "median unfolded", round(float(np.median([d["unfolded"] for d in ch.values()])), 2), "median missing", round(float(np.median([d["missing"] for d in ch.values()])), 2), flush=True)
    json.dump(out, open(os.path.join(HERE, "disorder_features.json"), "w"))
