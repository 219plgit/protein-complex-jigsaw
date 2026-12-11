"""Are the bonds of an interface in patches, and how much of the interface rests on one residue?  For patch_test.py.

For each interface (heavy atoms of protein residues):
  hydrogen bonds (N or O with N or O within 3.5 A) grouped into patches by single linkage of their midpoints at 6 A:
      hbond_patches, largest_hbond_patch (share of the bonds in the largest patch);
  contacts (atom pairs within 4.5 A) grouped the same way at 6 A: contact_patches, largest_contact_patch;
  residues: the share of the contacts made by the residue that makes most (top_residue) and by the three that make most
      (top3_residues), over the residues of both chains, and the effective number of residues that carry the contacts
      (exponential of the entropy of their shares; effective_residues).  A substitution of one residue removes at most top_residue.
Complexes: the 25 with reported subcomplexes (STRUCTURES_DIR) and, when a second folder is given, the 20S proteasome of ten species.
  python3 patch_features.py STRUCTURES_DIR [PROTEASOME_DIR]   ->  patch_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def patches(P, link=6.0):
    if len(P) == 0: return 0, 0.0
    pr = cKDTree(P).query_pairs(link, output_type="ndarray"); n = len(P)
    k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False) if len(pr) else (n, np.arange(n))
    return int(k), float(np.bincount(lab).max() / n)
if __name__ == "__main__":
    op = os.path.join(HERE, "patch_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (os.path.join(sys.argv[1], d["file"]), [(e["a"], e["b"]) for e in d["interfaces"]])
    if len(sys.argv) > 2:
        for pdb, d in json.load(open(os.path.join(HERE, "proteasome_depth_features.json"))).items(): jobs["proteasome " + pdb] = (os.path.join(sys.argv[2], pdb + "-assembly1.cif"), [(e["a"], e["b"]) for e in d["interfaces"]])
    for name, (f, pairs) in jobs.items():
        if name in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", f))); A = {}
        for c in {c for p in pairs for c in p}:
            at = [(x.coord, (x.element or "").upper() in ("N", "O"), i) for i, r in enumerate(model[c]) if r.id[0] == " " for x in r if (x.element or "").upper() not in ("H", "D")]
            A[c] = (np.array([q[0] for q in at], float), np.array([q[1] for q in at]), np.array([q[2] for q in at]))
        rows = []
        for a, b in pairs:
            Xa, Pa, Ra = A[a]; Xb, Pb, Rb = A[b]; pr = cKDTree(Xa).query_ball_tree(cKDTree(Xb), 4.5); I = np.array([i for i, js in enumerate(pr) for _ in js], int); J = np.array([j for js in pr for j in js], int)
            if len(I) == 0: rows.append(dict(a=a, b=b, contacts=0)); continue
            d = np.linalg.norm(Xa[I] - Xb[J], axis=1); mid = (Xa[I] + Xb[J]) / 2; hb = Pa[I] & Pb[J] & (d <= 3.5); nh, lh = patches(mid[hb]); nc, lc = patches(mid)
            cnt = np.concatenate([np.bincount(Ra[I])[np.unique(Ra[I])], np.bincount(Rb[J])[np.unique(Rb[J])]]).astype(float); sh = np.sort(cnt / cnt.sum())[::-1]
            rows.append(dict(a=a, b=b, contacts=int(len(I)), hbonds=int(hb.sum()), hbond_patches=nh, largest_hbond_patch=lh, contact_patches=nc, largest_contact_patch=lc, residues=int(len(sh)),
                             top_residue=float(sh[0]), top3_residues=float(sh[:3].sum()), effective_residues=float(np.exp(-(sh * np.log(sh)).sum()))))
        out[name] = rows; json.dump(out, open(op, "w")); print(name, len(rows), flush=True)
