"""Interface table of a biological assembly that the deposited mmCIF file defines by symmetry operations
(_pdbx_struct_assembly_gen): the operations are applied to the chains, and interfaces are counted as in pcjigsaw.contacts
(heavy atoms within 5 A, at least three residues in contact on each chain, chains of at least 20 residues).
Copies made by operation k > 1 are named <chain>-k, as in the assembly files of the Protein Data Bank.

  python3 assemble.py file.cif assembly_id  ->  JSON on standard output"""
import sys, os, json
import numpy as np
from Bio.PDB import MMCIFParser, NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

def assembly_network(path, assembly, cutoff=5.0, min_res=3, min_chain=20):
    d = MMCIF2Dict(path); L = lambda k: d[k] if isinstance(d[k], list) else [d[k]]
    gen = dict(zip(L("_pdbx_struct_assembly_gen.assembly_id"), L("_pdbx_struct_assembly_gen.oper_expression")))
    ops = [o.strip() for o in gen[str(assembly)].split(",")]; ids = L("_pdbx_struct_oper_list.id"); mats = {}
    for n, i in enumerate(ids):
        R = np.array([[float(L(f"_pdbx_struct_oper_list.matrix[{r}][{c}]")[n]) for c in (1, 2, 3)] for r in (1, 2, 3)]); t = np.array([float(L(f"_pdbx_struct_oper_list.vector[{r}]")[n]) for r in (1, 2, 3)])
        mats[i] = (R, t)
    ent = dict(zip(L("_entity.id"), L("_entity.pdbx_description"))); name = {}
    for eid, strands in zip(L("_entity_poly.entity_id"), L("_entity_poly.pdbx_strand_id")):
        for c in str(strands).split(","): name[c.strip()] = str(ent.get(eid, "")).strip()
    model = next(iter(MMCIFParser(QUIET=True).get_structure("s", path))); atoms = []; chains = {}
    class A:                                   # a light atom: coordinates, residue key and chain of the copy
        __slots__ = ("coord", "res", "chain")
        def get_coord(self): return self.coord
    for k, op in enumerate(ops):
        R, t = mats[op]
        for chain in model:
            res = [r for r in chain if r.id[0] == " "]
            if len(res) < min_chain: continue
            cid = chain.id if k == 0 else f"{chain.id}-{k + 1}"; chains[cid] = dict(name=name.get(chain.id, ""), residues=len(res))
            for r in res:
                for a in r:
                    if (a.element or "").upper() in ("H", "D"): continue
                    x = A(); x.coord = (R @ a.coord + t).astype("f"); x.res = (cid, r.id); x.chain = cid; atoms.append(x)
    order = list(chains); pairs = {}
    for a, b in NeighborSearch(atoms).search_all(cutoff, level="A"):
        ca, cb = a.chain, b.chain
        if ca == cb: continue
        if order.index(ca) > order.index(cb): a, b, ca, cb = b, a, cb, ca
        p = pairs.setdefault((ca, cb), [0, set(), set()]); p[0] += 1; p[1].add(a.res); p[2].add(b.res)
    inter = [dict(a=ca, b=cb, atom_pairs=n, ra=len(sa), rb=len(sb)) for (ca, cb), (n, sa, sb) in sorted(pairs.items(), key=lambda kv: (order.index(kv[0][0]), order.index(kv[0][1]))) if len(sa) >= min_res and len(sb) >= min_res]
    return dict(chains=chains, interfaces=inter)

if __name__ == "__main__":
    print(json.dumps(assembly_network(sys.argv[1], sys.argv[2]), indent=1))
