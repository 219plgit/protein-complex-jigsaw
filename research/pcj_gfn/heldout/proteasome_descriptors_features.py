"""For the interfaces of the 20S proteasome of ten species (proteasome_depth_features.json): the atom pairs at 5-10 A by class
(N/O with N/O, C with C, N/O with C) and the compactness of each chain (surface of the chain alone over 6.3 M^0.73, as in
pcjigsaw.contacts), for proteasome_descriptors_test.py.
  python3 proteasome_descriptors_features.py STRUCTURES_DIR   ->  proteasome_descriptors_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
from pcjigsaw.contacts import _surface
if __name__ == "__main__":
    sdir = sys.argv[1]; D = json.load(open(os.path.join(HERE, "proteasome_depth_features.json"))); out = {}
    for pdb, d in D.items():
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, pdb + "-assembly1.cif")))); T = {}; comp = {}
        for c in d["ring"]:
            res = [r for r in model[c] if r.id[0] == " "]; el = np.array([(x.element or "").upper() for r in res for x in r]); xyz = np.array([x.coord for r in res for x in r], float)
            T[c] = (cKDTree(xyz[np.isin(el, ("N", "O"))]), cKDTree(xyz[el == "C"])); comp[c] = _surface([model[c]]) / (6.3 * (110.0 * len(res)) ** 0.73)
        sh = lambda u, v: int(np.diff(u.count_neighbors(v, np.array([5.0, 10.0])))[0]); I = []
        for x in d["interfaces"]:
            A, B = T[x["a"]], T[x["b"]]; I.append(dict(a=x["a"], b=x["b"], polar=sh(A[0], B[0]), carbon=sh(A[1], B[1]), mixed=sh(A[0], B[1]) + sh(A[1], B[0])))
        out[pdb] = dict(compactness=comp, interfaces=I); print(pdb, flush=True)
    json.dump(out, open(os.path.join(HERE, "proteasome_descriptors_features.json"), "w"))
