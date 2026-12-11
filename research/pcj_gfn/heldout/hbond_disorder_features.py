"""Hydrogen bonds of every interface and the compactness of every chain taken alone, for the complexes of composition_features.py.
Hydrogen bonds: pairs of N or O atoms of two chains within 3.5 A (no hydrogen atoms are placed; a count of polar contacts).
Compactness of a chain alone: its solvent-accessible surface taken out of the complex (Shrake and Rupley, probe 1.4 A) divided by
the surface expected for a globular protein of the same mass, 6.3 M^0.73 A^2 (Miller et al. 1987, J Mol Biol 196:641), with
M = 110 Da per residue.  A ratio well above 1 marks a chain that is extended or wrapped around its partners and is unlikely to be
folded alone: a proxy for folding on binding, available from the structure.
  python3 hbond_disorder_features.py STRUCTURES_DIR   ->  hbond_disorder_features.json"""
import sys, os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser, NeighborSearch
from pcjigsaw.contacts import _surface

def features(path, chains, pairs):
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", path))); by = {c.id: c for c in model}; want = {frozenset(p) for p in pairs}; hb = {}
    atoms = [a for c in chains for r in by[c] if r.id[0] == " " for a in r if (a.element or "").upper() in ("N", "O")]
    for a, b in NeighborSearch(atoms).search_all(3.5, level="A"):
        ca, cb = a.get_parent().get_parent().id, b.get_parent().get_parent().id
        if ca != cb and frozenset((ca, cb)) in want: hb[frozenset((ca, cb))] = hb.get(frozenset((ca, cb)), 0) + 1
    ch = {}
    for c in chains:
        n = sum(1 for r in by[c] if r.id[0] == " "); s = _surface([by[c]]); ch[c] = dict(residues=n, surface_alone=s, compactness_ratio=s / (6.3 * (110.0 * n) ** 0.73))
    return dict(chains=ch, interfaces=[dict(a=a, b=b, hydrogen_bonds=hb.get(frozenset((a, b)), 0)) for a, b in pairs])

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "hbond_disorder_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], d["chains"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", sorted(c1["chains"]), [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        if pdb in out: continue
        out[pdb] = features(os.path.join(sdir, f), chains, pairs); json.dump(out, open(op, "w"), indent=1); r = [v["compactness_ratio"] for v in out[pdb]["chains"].values()]; h = [x["hydrogen_bonds"] for x in out[pdb]["interfaces"]]
        print(pdb, "hydrogen bonds per interface, median", sorted(h)[len(h) // 2], "range", min(h), max(h), "| compactness ratio", round(min(r), 2), "to", round(max(r), 2), flush=True)
