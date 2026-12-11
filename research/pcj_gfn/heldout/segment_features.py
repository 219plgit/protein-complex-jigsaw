"""The interface as a set of segments rather than a set of residues.

Two interfaces with the same shares of helix, strand and coil can be built very differently: one of two long helices, another of
eight short stretches of coil.  loop_features.py counts residues; this script counts the pieces they come in.  For every interface
of the complexes of the comparison tables it reports, over the residues in contact (heavy atoms within 5 A, as in
loop_features.py), grouped into runs that follow one another along a chain:

  segments            number of runs of residues in contact, over both chains
  segments_per_chain  the same divided by the two chains
  mean_run, max_run   length of those runs, in residues
  helix/strand/coil_segments   runs whose residues are mostly of that secondary structure (the annotations of the deposited file)
  longest_helix, longest_strand   the longest run of each, in residues

A large interface made of few long runs is a different object from one of the same size made of many short ones, and the second is
what a flexible, induced-fit contact looks like.

  python3 segment_features.py STRUCTURES_DIR   ->  segment_features.json
  (the same files as loop_features.py; see its header for the download commands)"""
import sys, os, json, warnings, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from loop_features import secondary

def runs(nums):
    """[3,4,5,9,10] -> [[3,4,5],[9,10]]"""
    out = []
    for n in sorted(nums):
        if out and n == out[-1][-1] + 1: out[-1].append(n)
        else: out.append([n])
    return out

def features(path, chains, pairs):
    st = MMCIFParser(QUIET=True).get_structure("s", path); model = next(iter(st)); by = {c.id: c for c in model}
    ss = secondary(MMCIF2Dict(path)); seq = {}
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
        rs = res.get(frozenset((a, b)), set()); segs = []
        for c in (a, b):
            pos = [seq[(c, rid)] for (ch, rid) in rs if ch == c and (c, rid) in seq]
            for run in runs(pos):
                kinds = [ss.get((c.split("-")[0], q), "C") for q in run]
                kind = max("HEC", key=lambda k: kinds.count(k))
                segs.append((kind, len(run)))
        n = len(segs) or 1
        lens = [L for _, L in segs] or [0]
        out.append(dict(a=a, b=b, residues=len(rs), segments=len(segs), segments_per_chain=len(segs) / 2.0,
                        mean_run=sum(lens) / n, max_run=max(lens),
                        helix_segments=sum(1 for k, _ in segs if k == "H"), strand_segments=sum(1 for k, _ in segs if k == "E"),
                        coil_segments=sum(1 for k, _ in segs if k == "C"),
                        longest_helix=max([L for k, L in segs if k == "H"] or [0]),
                        longest_strand=max([L for k, L in segs if k == "E"] or [0])))
    return out, len(ss)

if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "segment_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}
    jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json", "large_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items():
            jobs[pdb] = (d["file"], d["chains"], [(e["a"], e["b"]) for e in d["interfaces"]])
    for pdb, (f, chains, pairs) in jobs.items():
        if pdb in out: continue
        try: fe, nss = features(os.path.join(sdir, f), chains, pairs)
        except Exception as e: print(pdb, "skipped:", e, flush=True); continue
        if nss == 0: print(pdb, "no secondary-structure annotation; left out", flush=True); continue
        out[pdb] = fe; json.dump(out, open(op, "w"), indent=1)
        print(pdb, len(pairs), "interfaces; mean %.1f segments, mean run %.1f residues" %
              (sum(x["segments"] for x in fe) / len(fe), sum(x["mean_run"] for x in fe) / len(fe)), flush=True)
