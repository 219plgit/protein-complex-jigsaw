"""Atom pairs of two chains by class of atom and by shell of distance, for the 25 complexes with reported subcomplexes.
Heavy atoms of the protein residues.  Classes: polar (N or O with N or O), carbon (C with C), mixed (N or O with C);
charged groups: opposite (Lys NZ, Arg NE/NH1/NH2 with Asp OD1/OD2, Glu OE1/OE2) and like (both positive or both negative).
Shells (A): 0-2.8, 2.8-3.2, 3.2-3.5, 3.5-4, 4-4.5, 4.5-5, 5-6, 6-7, 7-8, 8-10, 10-12.
  python3 polar_range_features.py STRUCTURES_DIR   ->  polar_range_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
EDGES = (2.8, 3.2, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12); POS = {("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2")}; NEG = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
def tree(x): return cKDTree(np.array(x, float).reshape(-1, 3))
def shells(ta, tb): return [int(n) for n in np.diff(np.concatenate(([0], ta.count_neighbors(tb, np.array(EDGES, float)))))]
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); T = {}
        for c in {c for p in pairs for c in p}:
            g = dict(polar=[], carbon=[], pos=[], neg=[])
            for r in model[c]:
                if r.id[0] != " ": continue
                for x in r:
                    el = (x.element or "").upper()
                    if el in ("N", "O"): g["polar"].append(x.coord)
                    elif el == "C": g["carbon"].append(x.coord)
                    if (r.get_resname(), x.get_id()) in POS: g["pos"].append(x.coord)
                    if (r.get_resname(), x.get_id()) in NEG: g["neg"].append(x.coord)
            T[c] = {k: tree(v) for k, v in g.items()}
        add = lambda u, v: [i + j for i, j in zip(u, v)]; rows = []
        for a, b in pairs:
            A, B = T[a], T[b]
            rows.append(dict(a=a, b=b, polar=shells(A["polar"], B["polar"]), carbon=shells(A["carbon"], B["carbon"]), mixed=add(shells(A["polar"], B["carbon"]), shells(A["carbon"], B["polar"])),
                             opposite=add(shells(A["pos"], B["neg"]), shells(A["neg"], B["pos"])), like=add(shells(A["pos"], B["pos"]), shells(A["neg"], B["neg"]))))
        out[pdb] = rows; print(pdb, len(rows), flush=True)
    json.dump(dict(edges=EDGES, complexes=out), open(os.path.join(HERE, "polar_range_features.json"), "w"))
