"""Amino-acid composition of every interface of the complexes used in the comparisons (benchmark_test.py, independent_test.py,
large_test.py, complex I).  Two residues of different chains are in contact when any of their heavy atoms are within 5 A.  For each
interface: the residues in contact on both chains, by residue name; and the names of the two chains (the same name = the same protein).
The structure files are not kept here.
  python3 composition_features.py STRUCTURES_DIR   ->  composition_features.json"""
import sys, os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

def features(path, chains, pairs):
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", path))); by = {c.id: c for c in model}; d = MMCIF2Dict(path); L = lambda v: v if isinstance(v, list) else [v]
    ent = {}
    for eid, strands in zip(L(d.get("_entity_poly.entity_id", [])), L(d.get("_entity_poly.pdbx_strand_id", []))):
        for c in str(strands).split(","): ent[c.strip()] = eid
    atoms = [a for c in chains for r in by[c] if r.id[0] == " " for a in r if (a.element or "").upper() not in ("H", "D")]; want = {frozenset(p) for p in pairs}; res = {}
    for a, b in NeighborSearch(atoms).search_all(5.0, level="A"):
        ra, rb = a.get_parent(), b.get_parent(); ca, cb = ra.get_parent().id, rb.get_parent().id
        if ca != cb and frozenset((ca, cb)) in want: res.setdefault(frozenset((ca, cb)), set()).update([(ca, ra.id, ra.get_resname()), (cb, rb.id, rb.get_resname())])
    out = []
    for a, b in pairs:
        comp = {}
        for _, _, name in res.get(frozenset((a, b)), ()): comp[name] = comp.get(name, 0) + 1
        out.append(dict(a=a, b=b, residues=comp, same_protein=ent.get(a.split("-")[0]) is not None and ent.get(a.split("-")[0]) == ent.get(b.split("-")[0])))
    return out

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "composition_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}
    jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], d["chains"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", sorted(c1["chains"]), [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        if pdb in out: continue
        out[pdb] = features(os.path.join(sdir, f), chains, pairs); json.dump(out, open(op, "w"), indent=1); print(pdb, len(pairs), sum(1 for x in out[pdb] if x["same_protein"]), "between copies of one protein;", min(sum(x["residues"].values()) for x in out[pdb]), "residues in the smallest", flush=True)
