"""Interatomic distances across every interface, for the complexes of composition_features.py.

From the distances between the heavy atoms of the two chains:
  pairs_4, pairs_8, pairs_12   number of atom pairs within 4, 8 and 12 A
  tightness         pairs within 4 A over pairs within 8 A: the share of the near neighbours that are in contact
  distance_sum      sum of 1/d^2 over the pairs within 12 A (A^-2): a size in which close pairs count more
  cross_exponent    slope of the logarithm of the number of pairs within r on the logarithm of r, r = 4, 5, 6, 8, 10, 12 A: how fast the
                    neighbourhood of the partner fills as the distance grows
  correlation_dimension   the same slope for the pairs among the atoms of the interface region (the atoms within 5 A of the partner),
                    r = 3, 4, 5, 6, 8, 10 A: the correlation dimension of the region (Grassberger and Procaccia 1983), 2 for a sheet and
                    towards 3 for a region filled in depth; a fractal dimension that needs fewer points than box counting
  python3 distance_features.py STRUCTURES_DIR   ->  distance_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree

def slope(x, y):
    x = np.log(np.asarray(x, float)); y = np.log(np.asarray(y, float)); return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())

def feats(XA, XB):
    ta, tb = cKDTree(XA), cKDTree(XB); R = (4.0, 5.0, 6.0, 8.0, 10.0, 12.0); cnt = [int(ta.count_neighbors(tb, r)) for r in R]
    if cnt[0] == 0: return None
    d = ta.sparse_distance_matrix(tb, 12.0, output_type="coo_matrix").data; da, _ = tb.query(XA); db, _ = ta.query(XB); X = np.vstack([XA[da <= 5.0], XB[db <= 5.0]]); t = cKDTree(X); Rr = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    cc = [(int(t.count_neighbors(t, r)) - len(X)) / 2 for r in Rr]
    return dict(pairs_4=cnt[0], pairs_8=cnt[3], pairs_12=cnt[5], tightness=cnt[0] / cnt[3], distance_sum=float((1.0 / d ** 2).sum()), cross_exponent=slope(R, cnt), correlation_dimension=slope(Rr, cc) if min(cc) > 0 else None)

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "distance_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        if pdb in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); xyz = {}
        for a, b in pairs:
            for c in (a, b):
                if c not in xyz: xyz[c] = np.array([at.coord for r in model[c] if r.id[0] == " " for at in r if (at.element or "").upper() not in ("H", "D")], float)
        out[pdb] = [dict(a=a, b=b, **(feats(xyz[a], xyz[b]) or {})) for a, b in pairs]; json.dump(out, open(op, "w"), indent=1)
        v = [x for x in out[pdb] if x.get("correlation_dimension") is not None]; print(pdb, len(pairs), "interfaces; tightness", round(min(x["tightness"] for x in v), 3), "-", round(max(x["tightness"] for x in v), 3), "; correlation dimension", round(min(x["correlation_dimension"] for x in v), 2), "-", round(max(x["correlation_dimension"] for x in v), 2),
              "; cross exponent", round(min(x["cross_exponent"] for x in v), 2), "-", round(max(x["cross_exponent"] for x in v), 2), "; missing", len(pairs) - len(v), flush=True)
