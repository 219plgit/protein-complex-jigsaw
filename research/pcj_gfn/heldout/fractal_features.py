"""Fractal dimension of the surface of every interface, for the complexes of composition_features.py.

The area of a surface measured with a probe of radius R falls as R grows, the faster the rougher the surface: A(R) ~ R^(2 - D), where
D is the fractal dimension (2 for a smooth surface; about 2.1 to 2.4 for proteins; Lewis and Rees 1985, Science 230:1163).
For each interface: the atoms of the two chains that lose accessible surface when the chains are put together (probe 1.4 A, at
least 0.05 A^2 of contact surface) form the interface patch; the contact surface of the patch (the part of the van der Waals surface that the probe touches:
accessible surface of each atom x (r / (r + R))^2) in the two chains taken alone is measured with probes of
1.0, 1.4, 2.0, 2.8 and 4.0 A (Shrake and Rupley, 60 points per atom); D = 2 - slope of log A on log R (least squares).
The contact surface leaves out the re-entrant part of the molecular surface, so the values (about 2.7 to 3.0) are higher than those
of Lewis and Rees and serve to compare interfaces with each other: a roughness index, larger for a rougher patch.
  python3 fractal_features.py STRUCTURES_DIR   ->  fractal_features.json"""
import sys, os, json, math, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Model import Model as BModel
from Bio.PDB.Chain import Chain as BChain
PROBES = (1.0, 1.4, 2.0, 2.8, 4.0); VDW = dict(C=1.7, N=1.55, O=1.52, S=1.8, SE=1.9, P=1.8)

def clean(ch):
    c = BChain(ch.id)
    for r in ch:
        if r.id[0] != " ": continue
        r2 = r.copy()
        for a in list(r2):
            if (a.element or "").upper() in ("H", "D"): r2.detach_child(a.get_id())
        c.add(r2)
    return c

def atom_sasa(chains, probe):
    m = BModel(0)
    for c in chains: m.add(c.copy())
    ShrakeRupley(probe_radius=probe, n_points=60).compute(m, level="A")
    # contact surface: the part of the van der Waals surface of the atom that the probe touches = accessible surface x (r / (r + R))^2
    return {(c.id, a.get_parent().id, a.get_id()): a.sasa * (VDW.get((a.element or "C").upper(), 1.8) / (VDW.get((a.element or "C").upper(), 1.8) + probe)) ** 2 for c in m for a in c.get_atoms()}

def slope(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n; return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

def features(path, chains, pairs):
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", path))); by = {c: clean(model[c]) for c in chains}
    alone = {c: {p: atom_sasa([by[c]], p) for p in PROBES} for c in chains}; out = []
    for a, b in pairs:
        both = atom_sasa([by[a], by[b]], 1.4); patch = [k for c in (a, b) for k, v in alone[c][1.4].items() if v - both[k] > 0.05]
        area = [sum(alone[k[0]][p][k] for k in patch) for p in PROBES]
        D = 2 - slope([math.log(p) for p in PROBES], [math.log(x) for x in area]) if patch and min(area) > 0 else None
        out.append(dict(a=a, b=b, patch_atoms=len(patch), patch_area=dict(zip(map(str, PROBES), area)), fractal_dimension=D))
    return out

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "fractal_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], d["chains"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", sorted(c1["chains"]), [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        if pdb in out: continue
        out[pdb] = features(os.path.join(sdir, f), chains, pairs); json.dump(out, open(op, "w"), indent=1); D = [x["fractal_dimension"] for x in out[pdb] if x["fractal_dimension"] is not None]
        print(pdb, len(pairs), "interfaces; fractal dimension", round(min(D), 2), "to", round(max(D), 2), "; without a patch:", len(pairs) - len(D), flush=True)
