"""Bonds and steric hindrance at an interface, for the 25 complexes with reported subcomplexes.  Heavy atoms of protein residues.
For each interface:
  hbonds            N or O with N or O within 3.5 A (hydrogen-bond range)
  contacts          other heavy-atom pairs between 3.3 and 4.5 A (van der Waals contact)
  close_33, close_30   pairs that are not N/O with N/O and lie within 3.3 A and within 3.0 A: closer than a van der Waals contact
                    allows, so sterically strained (a carbon has a radius of 1.7 A)
  region_atoms, region_rg   the atoms of either chain within 5 A of the partner, and their radius of gyration
  hbond_rg, contact_rg      radius of gyration of the midpoints of the hydrogen bonds and of the contacts
  hbond_nn          mean distance from the midpoint of a hydrogen bond to the nearest other one
  hbond_residue_pairs   number of different residue pairs that make the hydrogen bonds
  python3 steric_features.py STRUCTURES_DIR   ->  steric_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
rg = lambda P: float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean())) if len(P) > 1 else 0.0
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); A = {}
        for c in {c for p in pairs for c in p}:
            at = [(x.coord, (x.element or "").upper(), i) for i, r in enumerate(model[c]) if r.id[0] == " " for x in r if (x.element or "").upper() not in ("H", "D")]
            A[c] = (np.array([q[0] for q in at], float), np.array([q[1] in ("N", "O") for q in at]), np.array([q[2] for q in at]))
        rows = []
        for a, b in pairs:
            Xa, Pa, Ra = A[a]; Xb, Pb, Rb = A[b]; ta, tb = cKDTree(Xa), cKDTree(Xb); pr = ta.query_ball_tree(tb, 4.5); I, J = [], []
            for i, js in enumerate(pr): I += [i] * len(js); J += js
            I = np.array(I, int); J = np.array(J, int); d = np.linalg.norm(Xa[I] - Xb[J], axis=1) if len(I) else np.zeros(0); pol = Pa[I] & Pb[J] if len(I) else np.zeros(0, bool)
            hb = pol & (d <= 3.5); ct = ~hb & (d >= 3.3); mid = (Xa[I] + Xb[J]) / 2 if len(I) else np.zeros((0, 3)); H = mid[hb]
            nn = float(np.mean(cKDTree(H).query(H, 2)[0][:, 1])) if len(H) > 1 else 0.0
            ia = np.unique([i for i, js in enumerate(ta.query_ball_tree(tb, 5.0)) if js]); ib = np.unique([j for js in ta.query_ball_tree(tb, 5.0) for j in js]); reg = np.vstack([Xa[ia], Xb[ib]]) if len(ia) else np.zeros((0, 3))
            rows.append(dict(a=a, b=b, hbonds=int(hb.sum()), contacts=int(ct.sum()), close_33=int((~pol & (d < 3.3)).sum()), close_30=int((~pol & (d < 3.0)).sum()), region_atoms=int(len(reg)), region_rg=rg(reg) if len(reg) else 0.0,
                             hbond_rg=rg(H), contact_rg=rg(mid[ct]), hbond_nn=nn, hbond_residue_pairs=int(len({(int(Ra[i]), int(Rb[j])) for i, j in zip(I[hb], J[hb])}))))
        out[pdb] = rows; print(pdb, len(rows), flush=True)
    json.dump(out, open(os.path.join(HERE, "steric_features.json"), "w"))
