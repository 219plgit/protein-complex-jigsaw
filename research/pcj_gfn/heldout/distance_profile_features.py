"""The number of atom pairs of two chains within each of a series of distances, for the complexes of composition_features.py.
Heavy atoms of the protein residues; distances 4, 5, 6, 8, 10, 12, 14, 16, 20 and 24 A.
  python3 distance_profile_features.py STRUCTURES_DIR   ->  distance_profile_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
RADII = (4, 5, 6, 8, 10, 12, 14, 16, 20, 24)
if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "distance_profile_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        if pdb in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); tr = {}
        for a, b in pairs:
            for c in (a, b):
                if c not in tr: tr[c] = cKDTree(np.array([at.coord for r in model[c] if r.id[0] == " " for at in r if (at.element or "").upper() not in ("H", "D")], float))
        out[pdb] = [dict(a=a, b=b, pairs={str(r): int(n) for r, n in zip(RADII, tr[a].count_neighbors(tr[b], np.array(RADII, float)))}) for a, b in pairs]; json.dump(out, open(op, "w")); print(pdb, len(pairs), flush=True)
