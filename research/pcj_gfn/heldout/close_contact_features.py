"""Close contacts between two chains, by amino acid, for the complexes of composition_features.py.

A close contact: two heavy atoms of the two chains within 4 A.  For each interface: the number of close contacts; for each of the
twenty amino acids, the number of close contacts in which at least one of the two atoms belongs to a residue of that kind; and by
class: both atoms of the main chain (N, CA, C, O), both of side chains, one of each; both residues apolar, both polar or charged,
one of each; both residues aromatic (Phe, Tyr, Trp, His); salt bridges (a carboxylate oxygen of Asp or Glu with a side-chain
nitrogen of Lys or Arg).
  python3 close_contact_features.py STRUCTURES_DIR   ->  close_contact_features.json"""
import sys, os, json, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
AA = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(); POLAR = set("ASP GLU LYS ARG HIS ASN GLN SER THR TYR".split()); AROM = set("PHE TYR TRP HIS".split()); BB = {"N", "CA", "C", "O", "OXT"}
ACID = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}; BASE = {("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2")}

def atoms(ch):
    xyz = []; info = []
    for r in ch:
        if r.id[0] != " ": continue
        for a in r:
            if (a.element or "").upper() not in ("H", "D"): xyz.append(a.coord); info.append((r.get_resname(), a.get_id()))
    return np.array(xyz, float).reshape(-1, 3), info

def feats(A, B):
    (XA, IA), (XB, IB) = A, B; pairs = cKDTree(XA).query_ball_tree(cKDTree(XB), 4.0); out = dict(close_contacts=0, by_amino_acid={a: 0 for a in AA}, main_main=0, side_side=0, main_side=0, apolar_apolar=0, polar_polar=0, apolar_polar=0, aromatic_aromatic=0, salt_bridges=0)
    for i, js in enumerate(pairs):
        ra, na = IA[i]
        for j in js:
            rb, nb = IB[j]; out["close_contacts"] += 1
            for k in {ra, rb}:
                if k in out["by_amino_acid"]: out["by_amino_acid"][k] += 1
            ba, bb = na in BB, nb in BB; out["main_main" if ba and bb else "side_side" if not ba and not bb else "main_side"] += 1
            pa, pb = ra in POLAR, rb in POLAR; out["polar_polar" if pa and pb else "apolar_apolar" if not pa and not pb else "apolar_polar"] += 1
            if ra in AROM and rb in AROM: out["aromatic_aromatic"] += 1
            if ((ra, na) in ACID and (rb, nb) in BASE) or ((ra, na) in BASE and (rb, nb) in ACID): out["salt_bridges"] += 1
    return out

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "close_contact_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], [(e["a"], e["b"]) for e in d["interfaces"]])
    c1 = json.load(open(os.path.join(HERE, "..", "joinflow", "c1_contacts.json")))["7ARD"]; jobs["7ARD"] = ("7ARD.cif", [(e["a"], e["b"]) for e in c1["interfaces"]])
    for pdb, (f, pairs) in jobs.items():
        if pdb in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); at = {}
        for a, b in pairs:
            for c in (a, b):
                if c not in at: at[c] = atoms(model[c])
        out[pdb] = [dict(a=a, b=b, **feats(at[a], at[b])) for a, b in pairs]; json.dump(out, open(op, "w")); n = [x["close_contacts"] for x in out[pdb]]; print(pdb, len(pairs), "interfaces; close contacts", min(n), "to", max(n), "; without any", sum(v == 0 for v in n), flush=True)
