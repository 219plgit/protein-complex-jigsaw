"""Buried surface area for the benchmark of Peterson et al. (2018), computed from the structure files.

Rule, fixed before the calculation.  Solvent-accessible surface: Shrake and Rupley, probe 1.4 A, 100 points per atom (Bio.PDB.SASA),
on the heavy atoms of the protein residues of the chains of the interface tables; water and other hetero groups are left out.
For every connected set of chains X the surface S(X) of the set taken out of the structure is computed.  Pairwise buried surface
of two chains in contact: S(A) + S(B) - S(AB).  Buried surface of a join of two subcomplexes: S(X) + S(Y) - S(XY).

  python3 bsa_tables.py STRUCTURES_DIR   ->  bsa_tables.json    (the structure files are not kept here)"""
import sys, os, json, itertools, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Model import Model as BModel
from Bio.PDB.Chain import Chain as BChain
warnings.filterwarnings("ignore")

def tables():
    pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); T = {}
    for p, d in pilot.items(): T[p] = (p + ".cif", list(d["chains"]), [(d["chains"][e["i"]], d["chains"][e["j"]]) for e in d["interfaces"]])
    from benchmark_test import HELD
    for p, (f, use) in HELD.items():
        d = held[f]; ch = [c for c in d["chains"] if use is None or c in use]; T[p] = (f, ch, [(e["a"], e["b"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch])
    extra = os.path.join(HERE, "benchmark_networks.json")
    if os.path.exists(extra):
        for p, d in json.load(open(extra)).items(): T[p] = (d["file"], list(d["chains"]), [(e["a"], e["b"]) for e in d["interfaces"]])
    return T

def surface(chains):
    m = BModel(0)
    for ch in chains:
        c = BChain(ch.id)
        for r in ch:
            if r.id[0] != " ": continue
            r2 = r.copy()
            for a in list(r2):
                if (a.element or "").upper() in ("H", "D"): r2.detach_child(a.get_id())
            c.add(r2)
        m.add(c)
    sr = ShrakeRupley(probe_radius=1.4, n_points=100); sr.compute(m, level="M"); return float(m.sasa)

if __name__ == "__main__":
    sdir = sys.argv[1]; out_path = os.path.join(HERE, "bsa_tables.json"); out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for pdb, (f, chains, E) in tables().items():
        if pdb in out or not os.path.exists(os.path.join(sdir, f)): continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure(pdb, os.path.join(sdir, f)))); by = {c.id: c for c in model}; adj = {c: set() for c in chains}
        for a, b in E: adj[a].add(b); adj[b].add(a)
        def connected(S):
            S = set(S); seen = {next(iter(S))}; todo = list(seen)
            while todo:
                u = todo.pop()
                for v in adj[u] & S - seen: seen.add(v); todo.append(v)
            return seen == S
        Sf = {}
        for k in range(1, len(chains) + 1):
            for sub in itertools.combinations(chains, k):
                if connected(sub): Sf["+".join(sub)] = surface([by[c] for c in sub])
        out[pdb] = dict(file=f, chains=chains, interfaces=[dict(a=a, b=b, buried_surface=Sf[a] + Sf[b] - Sf["+".join(c for c in chains if c in (a, b))]) for a, b in E], surface=Sf)
        json.dump(out, open(out_path, "w"), indent=1); print(pdb, len(Sf), "sets", [round(x["buried_surface"]) for x in out[pdb]["interfaces"]], flush=True)
