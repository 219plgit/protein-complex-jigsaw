"""How enclosed is each chain in the finished complex?  For enclosure_test.py.

For each chain of a complex, with all the other chains in place:
  free_directions   the share of 200 directions, spread evenly over the sphere, along which the backbone of the chain (its C-alpha
                    atoms) can be moved out of the complex in a straight line (steps of 1.5 A up to 75 A) without any C-alpha atom
                    coming within 3 A of a heavy atom of another chain: 0 = the chain is locked in, 0.5 = it lies on a flat face;
  buried_fraction   the share of its solvent-accessible surface that the other chains cover (Shrake and Rupley, probe 1.4 A).
Complexes: the 25 with reported subcomplexes (bsa_tables.json, independent_networks.json; structures in STRUCTURES_DIR) and, when a
second folder is given, the 20S proteasome of ten species (proteasome_depth_features.json), each chain in the complete particle and
in its own half (its alpha ring and beta ring; free_directions_in_half, buried_fraction_in_half).
  python3 enclosure_features.py STRUCTURES_DIR [PROTEASOME_DIR]   ->  enclosure_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree
N = 200; k = np.arange(N) + 0.5; phi = np.arccos(1 - 2 * k / N); th = np.pi * (1 + 5 ** 0.5) * k
DIRS = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1); STEPS = np.arange(1.5, 75.01, 1.5)
def coords(model, chains):
    heavy = {}; ca = {}
    for c in chains:
        res = [r for r in model[c] if r.id[0] == " "]
        heavy[c] = np.array([x.coord for r in res for x in r if (x.element or "").upper() not in ("H", "D")], float); ca[c] = np.array([r["CA"].coord for r in res if "CA" in r], float)
    return heavy, ca
def free(heavy, ca, c, others):
    tree = cKDTree(np.vstack([heavy[o] for o in others])); n = 0
    for d in DIRS:
        P = (ca[c][None, :, :] + STEPS[:, None, None] * d[None, None, :]).reshape(-1, 3)
        if not np.isfinite(tree.query(P, k=1, distance_upper_bound=3.0)[0]).any(): n += 1
    return n / N
def buried(model, chains):
    class Sel: pass
    sr = ShrakeRupley(probe_radius=1.4, n_points=60); out = {}
    for ch in list(model):
        if ch.id not in chains: model.detach_child(ch.id)
    for ch in model:
        for r in list(ch):
            if r.id[0] != " ": ch.detach_child(r.id)
    sr.compute(model, level="C"); inc = {ch.id: ch.sasa for ch in model}
    from Bio.PDB.Model import Model
    for ch in list(model):
        m = Model(0); par = ch.get_parent(); ch.detach_parent(); m.add(ch); sr.compute(m, level="C"); out[ch.id] = 1 - inc[ch.id] / ch.sasa if ch.sasa > 0 else 0.0; m.detach_child(ch.id); ch.set_parent(par)
    return out
if __name__ == "__main__":
    op = os.path.join(HERE, "enclosure_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (os.path.join(sys.argv[1], d["file"]), list(d["chains"]), None)
    if len(sys.argv) > 2:
        for pdb, d in json.load(open(os.path.join(HERE, "proteasome_depth_features.json"))).items(): jobs["proteasome " + pdb] = (os.path.join(sys.argv[2], pdb + "-assembly1.cif"), list(d["ring"]), d["ring"])
    for name, (f, chains, ring) in jobs.items():
        if name in out and ring and "buried_fraction_in_half" not in next(iter(out[name].values())):      # each half of the proteasome alone
            for lo in (True, False):
                model = next(iter(MMCIFParser(QUIET=True).get_structure("s", f))); bh = buried(model, {c for c in chains if (ring[c] < 2) == lo})
                for c, v in bh.items(): out[name][c]["buried_fraction_in_half"] = v
            json.dump(out, open(op, "w")); print(name, "halves", flush=True)
        if name in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", f))); heavy, ca = coords(model, chains); row = {c: dict(free_directions=free(heavy, ca, c, [o for o in chains if o != c])) for c in chains}
        if ring:
            for c in chains:
                half = [o for o in chains if (ring[o] < 2) == (ring[c] < 2)]; row[c]["free_directions_in_half"] = free(heavy, ca, c, [o for o in half if o != c]); row[c]["ring"] = ring[c]
        b = buried(model, set(chains))
        for c in chains: row[c]["buried_fraction"] = b[c]
        out[name] = row; json.dump(out, open(op, "w")); print(name, len(chains), "chains; free directions", " ".join(f"{row[c]['free_directions']:.2f}" for c in chains[:8]), flush=True)
