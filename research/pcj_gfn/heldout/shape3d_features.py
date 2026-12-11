"""The three-dimensional shape of every interface, for the complexes of composition_features.py.

The interface region of two chains: their heavy atoms within 5 A of an atom of the other chain.  Measured on its coordinates:
  planarity         rms distance of the atoms of the region from their least-squares plane (A); 0 for a flat interface
  rugosity          true area over projected area: half the buried surface divided by the area that the region covers when projected on
                    the plane (cells of 1 A within 1.9 A of a projected atom); 1 for a flat surface, larger for a folded one
  box dimension     fractal dimension of the region in space by box counting (boxes of 3, 4, 6, 8 and 12 A): 2 for a sheet, towards 3 when
                    the two surfaces are folded into each other
  interdigitation   depth over which the two chains overlap along the normal of the plane: the 90th percentile of the heights of the
                    atoms of one chain minus the 10th percentile of the other (A); larger when knobs of one fill holes of the other
  packing           mean number of atoms of the partner within 6 A of an atom of the region
  gap               mean distance from an atom of the region to the nearest atom of the partner (A)
  python3 shape3d_features.py STRUCTURES_DIR   ->  shape3d_features.json"""
import sys, os, json, math, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree

def shape(XA, XB, bsa):
    ta, tb = cKDTree(XA), cKDTree(XB); da, _ = tb.query(XA); db, _ = ta.query(XB); A = XA[da <= 5.0]; Bq = XB[db <= 5.0]
    if len(A) < 4 or len(Bq) < 4: return None
    X = np.vstack([A, Bq]); c = X.mean(0); U, sv, Vt = np.linalg.svd(X - c, full_matrices=False); n = Vt[2]
    if np.dot(Bq.mean(0) - A.mean(0), n) < 0: n = -n
    h = (X - c) @ n; planar = float(np.sqrt((h ** 2).mean())); P = (X - c) @ Vt[:2].T
    lo = P.min(0) - 3; nx, ny = (np.ceil((P.max(0) + 3 - lo)).astype(int) + 1); gx, gy = np.meshgrid(np.arange(nx) + lo[0], np.arange(ny) + lo[1], indexing="ij"); G = np.column_stack([gx.ravel(), gy.ravel()])
    proj = float((cKDTree(P).query(G)[0] <= 1.9).sum()); eps = (3.0, 4.0, 6.0, 8.0, 12.0); cnt = [len({tuple(v) for v in np.floor(X / e).astype(int)}) for e in eps]
    lx = np.log(eps); ly = np.log(cnt); D = float(-(((lx - lx.mean()) * (ly - ly.mean())).sum() / ((lx - lx.mean()) ** 2).sum()))
    hA = (A - c) @ n; hB = (Bq - c) @ n; inter = float(np.percentile(hA, 90) - np.percentile(hB, 10))
    pack = float((np.concatenate([[len(x) for x in tb.query_ball_point(A, 6.0)], [len(x) for x in ta.query_ball_point(Bq, 6.0)]])).mean())
    gap = float(np.concatenate([da[da <= 5.0], db[db <= 5.0]]).mean())
    return dict(atoms=int(len(X)), planarity=planar, projected_area=proj, rugosity=(bsa / 2) / proj if proj else None, box_dimension=D, interdigitation=inter, packing=pack, gap=gap)

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "shape3d_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
    J = os.path.join(HERE, "..", "joinflow"); c1 = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    jobs["7ARD"] = ("7ARD.cif", [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in c1["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        if pdb in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); xyz = {}
        for a, b, _ in pairs:
            for c in (a, b):
                if c not in xyz: xyz[c] = np.array([at.coord for r in model[c] if r.id[0] == " " for at in r if (at.element or "").upper() not in ("H", "D")], float)
        out[pdb] = [dict(a=a, b=b, **(shape(xyz[a], xyz[b], s) or {})) for a, b, s in pairs]; json.dump(out, open(op, "w"), indent=1)
        v = [x for x in out[pdb] if "planarity" in x]; print(pdb, len(pairs), "interfaces; planarity", round(min(x["planarity"] for x in v), 1), "-", round(max(x["planarity"] for x in v), 1), "A; rugosity", round(min(x["rugosity"] for x in v), 2), "-", round(max(x["rugosity"] for x in v), 2),
                                 "; box dimension", round(min(x["box_dimension"] for x in v), 2), "-", round(max(x["box_dimension"] for x in v), 2), "; interdigitation", round(min(x["interdigitation"] for x in v), 1), "-", round(max(x["interdigitation"] for x in v), 1), flush=True)
