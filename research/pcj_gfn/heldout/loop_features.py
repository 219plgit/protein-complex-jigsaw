"""Secondary structure of every interface of the complexes used in the comparisons: the fraction of the contacting residues in
helices, in strands and in neither (coil).  A coil-rich interface is the flexible one; helices and strands are the structured part.

Residues in contact: any heavy atoms of two residues of different chains within 5 A, as in composition_features.py.  Secondary
structure: the annotations of the deposited file, HELX records of _struct_conf for helices and _struct_sheet_range for strands, as in
the pilot script research/pcj_gfn/ss (ss_score.py); a residue in neither is counted as coil.  Interfaces of chains whose file carries
no annotation at all are left out, with a note.  The structure files are not kept here.

  python3 loop_features.py STRUCTURES_DIR   ->  loop_features.json
  (the files are those of extract.py and bsa_tables.json: for id in <PDB>; do curl -fsSL -O https://files.rcsb.org/download/$id.cif.gz;
   curl -fsSL -O https://files.rcsb.org/download/$id-assembly1.cif.gz; done; gunzip *.gz)"""
import sys, os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

def secondary(d):
    """(chain, label_seq_id) -> H or E, from the annotations of the deposited file"""
    L = lambda v: [] if v is None else (v if isinstance(v, list) else [v]); ss = {}
    for t, b, e, c in zip(L(d.get("_struct_conf.conf_type_id")), L(d.get("_struct_conf.beg_label_seq_id")),
                          L(d.get("_struct_conf.end_label_seq_id")), L(d.get("_struct_conf.beg_auth_asym_id"))):
        if str(t).startswith("HELX") and str(b).isdigit() and str(e).isdigit():
            for q in range(int(b), int(e) + 1): ss[(c, q)] = "H"
    for b, e, c in zip(L(d.get("_struct_sheet_range.beg_label_seq_id")), L(d.get("_struct_sheet_range.end_label_seq_id")),
                       L(d.get("_struct_sheet_range.beg_auth_asym_id"))):
        if str(b).isdigit() and str(e).isdigit():
            for q in range(int(b), int(e) + 1): ss.setdefault((c, q), "E")
    return ss

def features(path, chains, pairs):
    st = MMCIFParser(QUIET=True).get_structure("s", path); model = next(iter(st)); by = {c.id: c for c in model}
    d = MMCIF2Dict(path); ss = secondary(d)
    seq = {}                                                  # (chain, residue id) -> label_seq_id, by order of the polymer
    for c in chains:
        n = 0
        for r in by[c]:
            if r.id[0] == " ": n += 1; seq[(c, r.id)] = n
    atoms = [a for c in chains for r in by[c] if r.id[0] == " " for a in r if (a.element or "").upper() not in ("H", "D")]
    want = {frozenset(p) for p in pairs}; res = {}
    for a, b in NeighborSearch(atoms).search_all(5.0, level="A"):
        ra, rb = a.get_parent(), b.get_parent(); ca, cb = ra.get_parent().id, rb.get_parent().id
        if ca != cb and frozenset((ca, cb)) in want:
            res.setdefault(frozenset((ca, cb)), set()).update([(ca, ra.id), (cb, rb.id)])
    out = []
    for a, b in pairs:
        rs = res.get(frozenset((a, b)), set()); k = {"H": 0, "E": 0, "C": 0}
        for c, rid in rs:
            k[ss.get((c.split("-")[0], seq.get((c, rid), -1)), "C")] += 1
        n = max(1, sum(k.values()))
        out.append(dict(a=a, b=b, residues=sum(k.values()), helix=k["H"] / n, strand=k["E"] / n, coil=k["C"] / n))
    return out, len(ss)

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "loop_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}
    jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], d["chains"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        if pdb in out: continue
        try:
            fe, nss = features(os.path.join(sdir, f), chains, pairs)
        except Exception as e:
            print(pdb, "skipped:", e, flush=True); continue
        if nss == 0: print(pdb, "no secondary-structure annotation in the file; left out", flush=True); continue
        out[pdb] = fe; json.dump(out, open(op, "w"), indent=1)
        print(pdb, len(pairs), "interfaces; mean coil fraction %.3f" % (sum(x["coil"] for x in fe) / len(fe)), flush=True)
