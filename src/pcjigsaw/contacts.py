"""Interfaces between the chains of a deposited or predicted structure: ``pcjigsaw-contacts``.

Reads one structure of a complex (mmCIF or PDB format) and writes one row per pair of chains that are in contact,
ready for ``pcjigsaw-analyse``.  The rule is that of the manuscript: heavy atoms of polymer residues within the
cut-off (5 A by default); a pair of chains is an interface when each chain has at least three residues in contact.

The asymmetric unit of a crystal structure is not always the biological assembly: give the assembly file when the
two differ.  The cut-off and the minimum number of residues are choices; report the values used.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

__all__ = ["chain_interfaces", "main"]


def _names_from_mmcif(path):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    d = MMCIF2Dict(path)
    aslist = lambda v: v if isinstance(v, list) else [v]
    ent = dict(zip(aslist(d.get("_entity.id", [])), aslist(d.get("_entity.pdbx_description", []))))
    out = {}
    for eid, strands in zip(aslist(d.get("_entity_poly.entity_id", [])), aslist(d.get("_entity_poly.pdbx_strand_id", []))):
        for c in str(strands).split(","):
            out[c.strip()] = str(ent.get(eid, "")).strip()
    return out


def chain_interfaces(path, cutoff=5.0, min_residues_in_contact=3, min_chain_residues=20):
    """Returns (chains, rows): chains = {chain id: (label, name, residues)}; rows = interfaces as dictionaries."""
    from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
    cif = os.path.splitext(path)[1].lower() in (".cif", ".mmcif")
    structure = (MMCIFParser(QUIET=True) if cif else PDBParser(QUIET=True)).get_structure("s", path)
    model = next(iter(structure))
    names = _names_from_mmcif(path) if cif else {}
    atoms = []; nres = {}
    for chain in model:
        res = [r for r in chain if r.id[0] == " "]
        if len(res) < min_chain_residues:
            continue
        nres[chain.id] = len(res)
        for r in res:
            for a in r:
                if (a.element or "").upper() not in ("H", "D"):
                    atoms.append(a)
    if len(nres) < 2:
        raise ValueError(f"{path}: fewer than two chains with at least {min_chain_residues} residues")
    pairs = {}
    for a, b in NeighborSearch(atoms).search_all(cutoff, level="A"):
        ra, rb = a.get_parent(), b.get_parent(); ca, cb = ra.get_parent().id, rb.get_parent().id
        if ca == cb:
            continue
        if ca > cb:
            ca, cb, ra, rb = cb, ca, rb, ra
        p = pairs.setdefault((ca, cb), [0, set(), set()]); p[0] += 1; p[1].add(ra.id); p[2].add(rb.id)
    order = list(nres); count = {}
    for c in order:
        count[names.get(c, "")] = count.get(names.get(c, ""), 0) + 1
    label = {}
    for c in order:
        nm = names.get(c, "")
        label[c] = nm if nm and nm != "?" and count[nm] == 1 else (f"{nm} [{c}]" if nm and nm != "?" else c)
    rows = []
    for (ca, cb), (n, sa, sb) in sorted(pairs.items(), key=lambda kv: (order.index(kv[0][0]), order.index(kv[0][1]))):
        if len(sa) >= min_residues_in_contact and len(sb) >= min_residues_in_contact:
            rows.append(dict(protein_a=label[ca], protein_b=label[cb], chain_a=ca, chain_b=cb, residues_a=len(sa),
                             residues_b=len(sb), atom_pairs=n))
    return {c: (label[c], names.get(c, ""), nres[c]) for c in order}, rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pcjigsaw-contacts", description=(
        "Interfaces between the chains of one structure of a complex (mmCIF or PDB), as a table for pcjigsaw-analyse."))
    ap.add_argument("structure", help="structure file (.cif or .pdb); give the biological assembly when it differs from the asymmetric unit")
    ap.add_argument("--out", default="interactions.csv")
    ap.add_argument("--proteins-out", default=None, help="also write the list of chains (name, chain, residues)")
    ap.add_argument("--cutoff", type=float, default=5.0, help="distance between heavy atoms, in angstrom (default 5)")
    ap.add_argument("--min-residues-in-contact", type=int, default=3, help="on each chain (default 3)")
    ap.add_argument("--min-chain-residues", type=int, default=20, help="shorter chains are ignored (default 20)")
    a = ap.parse_args(argv)
    try:
        chains, rows = chain_interfaces(a.structure, a.cutoff, a.min_residues_in_contact, a.min_chain_residues)
    except (ValueError, OSError) as e:
        print(f"pcjigsaw-contacts: {e}", file=sys.stderr); return 2
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["protein_a", "protein_b", "chain_a", "chain_b", "residues_a", "residues_b", "atom_pairs"])
        w.writeheader(); w.writerows(rows)
    if a.proteins_out:
        with open(a.proteins_out, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["name", "chain", "description", "residues"])
            for c, (lab, nm, n) in chains.items(): w.writerow([lab, c, nm, n])
    linked = {r["protein_a"] for r in rows} | {r["protein_b"] for r in rows}
    alone = [lab for lab, _, _ in chains.values() if lab not in linked]
    print(f"{len(chains)} chains, {len(rows)} interfaces (heavy atoms within {a.cutoff:g} A; at least "
          f"{a.min_residues_in_contact} residues in contact on each chain) -> {a.out}")
    if alone: print("chains without an interface: " + ", ".join(alone))
    print("The cut-off and the minimum number of residues are choices; report the values used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
