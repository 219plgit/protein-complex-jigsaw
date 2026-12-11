"""Buried surface and atom pairs within a series of distances for every interface of the 20S proteasome of ten species, with the ring
of each chain, for proteasome_depth_test.py.
Species of proteasome_species_networks.py with an assembly file (the Rhodococcus entry defines its assembly by symmetry operations and
is left for assemble.py).  Interfaces and buried surface: pcjigsaw.contacts.chain_interfaces(buried_surface=True).  Rings: the chain
centroids are projected on the first principal axis of their cloud (the axis of the cylinder) and cut in four groups of seven:
alpha, beta, beta, alpha.
  python3 proteasome_depth_features.py STRUCTURES_DIR   ->  proteasome_depth_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
from pcjigsaw.contacts import chain_interfaces
from proteasome_species_networks import SPECIES
RADII = (4, 6, 8, 10, 12, 14, 16, 20, 24)
if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "proteasome_depth_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}
    for pdb, (sp, dom) in SPECIES.items():
        f = os.path.join(sdir, pdb + "-assembly1.cif")
        if pdb in out or not os.path.exists(f): continue
        chains, rows = chain_interfaces(f, buried_surface=True); model = next(iter(MMCIFParser(QUIET=True).get_structure("s", f))); xyz = {}
        for c in chains: xyz[c] = np.array([at.coord for r in model[c] if r.id[0] == " " for at in r if (at.element or "").upper() not in ("H", "D")], float)
        ch = list(chains); cen = np.array([xyz[c].mean(0) for c in ch]); u = np.linalg.svd(cen - cen.mean(0))[2][0]; z = (cen - cen.mean(0)) @ u; order = np.argsort(z); ring = {}
        assert len(ch) == 28, (pdb, len(ch))
        for k in range(4):
            for i in order[7 * k:7 * k + 7]: ring[ch[i]] = k
        gaps = [float(z[order[7 * k]] - z[order[7 * k - 1]]) for k in (1, 2, 3)]; within = max(float(z[order[7 * k + 6]] - z[order[7 * k]]) for k in range(4)); tr = {c: cKDTree(xyz[c]) for c in ch}; I = []
        for r in rows:
            a, b = r["chain_a"], r["chain_b"]; I.append(dict(a=a, b=b, buried_surface=r["buried_surface"], pairs={str(q): int(n) for q, n in zip(RADII, tr[a].count_neighbors(tr[b], np.array(RADII, float)))}))
        out[pdb] = dict(species=sp, domain=dom, ring=ring, ring_gaps=gaps, largest_spread_within_a_ring=within, interfaces=I); json.dump(out, open(op, "w")); print(pdb, sp, len(I), "interfaces; gaps between rings", [round(g, 1) for g in gaps], "spread within", round(within, 1), flush=True)
