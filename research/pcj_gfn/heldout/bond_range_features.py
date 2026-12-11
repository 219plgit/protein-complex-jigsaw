"""Atom pairs of two chains in the ranges of distance of hydrogen bonds and of van der Waals contacts, for the 25 complexes with
reported subcomplexes.  Heavy atoms of the protein residues.
  hydrogen-bond range:   N or O with N or O, within 3.5 A;
  van der Waals contact: any two heavy atoms within 4.5 A that are not in the first class (carbon and sulfur contacts, and polar atoms
                         beyond hydrogen-bond distance); and of these, carbon with carbon within 4.5 A;
  shells of all heavy-atom pairs: 0-3.5, 3.5-4.5, 4.5-6, 6-8, 8-10, 10-12, 12-16 A.
  python3 bond_range_features.py STRUCTURES_DIR   ->  bond_range_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
EDGES = (3.5, 4.5, 6, 8, 10, 12, 16)
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); T = {}
        for a, b in pairs:
            for c in (a, b):
                if c in T: continue
                at = [(x.coord, (x.element or "").upper()) for r in model[c] if r.id[0] == " " for x in r if (x.element or "").upper() not in ("H", "D")]; xyz = np.array([q[0] for q in at], float); el = np.array([q[1] for q in at])
                T[c] = dict(all=cKDTree(xyz), polar=cKDTree(xyz[np.isin(el, ("N", "O"))]), carbon=cKDTree(xyz[el == "C"]))
        rows = []
        for a, b in pairs:
            cum = T[a]["all"].count_neighbors(T[b]["all"], np.array(EDGES, float)); hb = int(T[a]["polar"].count_neighbors(T[b]["polar"], 3.5)); cc = int(T[a]["carbon"].count_neighbors(T[b]["carbon"], 4.5))
            rows.append(dict(a=a, b=b, hydrogen_bond_range=hb, van_der_waals=int(cum[1]) - hb, carbon_carbon=cc, shells={f"{lo}-{hi}": int(n) for lo, hi, n in zip((0,) + EDGES[:-1], EDGES, np.diff(np.concatenate(([0], cum))))}))
        out[pdb] = rows; print(pdb, len(rows), flush=True)
    json.dump(out, open(os.path.join(HERE, "bond_range_features.json"), "w"))
