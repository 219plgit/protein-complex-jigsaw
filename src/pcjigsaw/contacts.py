"""Interfaces between the chains of a deposited or predicted structure: ``pcjigsaw-contacts``.

Reads one structure of a complex (mmCIF or PDB format, compressed with gzip or not) and writes one row per pair of chains
that are in contact, ready for ``pcjigsaw-analyse``.  The rule is that of the manuscript: heavy atoms of polymer residues within the
cut-off (5 A by default); a pair of chains is an interface when each chain has at least three residues in contact.

The asymmetric unit of a crystal structure is not always the biological assembly: give the assembly file when the
two differ.  The cut-off and the minimum number of residues are choices; report the values used.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

__all__ = ["chain_interfaces", "assembly_scores", "main"]

# Descriptors of an interface and their importance for the order of assembly (research/pcj_gfn/heldout/importance_weighted_test.py).
# Importance: minus the median, over 25 complexes with reported subcomplexes, of the Spearman correlation between the descriptor
# and the step at which the interface closes; positive when the descriptor goes with closing early.  Every descriptor but size is
# taken beyond size: minus the line (intercept, slope) on the natural logarithm of buried surface fitted on the same complexes.
POLAR_RESIDUES = frozenset("ASP GLU LYS ARG HIS ASN GLN SER THR TYR".split()); HOT_SPOT_RESIDUES = frozenset("TRP TYR ARG".split()); CHARGED_RESIDUES = frozenset("ASP GLU LYS".split())
DESCRIPTORS = ("apolar_fraction", "hot_spot_fraction", "uncharged_fraction", "hbond_density", "least_compact_chain")
IMPORTANCE = dict(size=0.7559, apolar_fraction=0.0813, hot_spot_fraction=-0.2135, uncharged_fraction=0.1471, hbond_density=-0.1324, least_compact_chain=-0.4526)
SIZE_LINE = dict(apolar_fraction=(0.354880, 0.015248), hot_spot_fraction=(0.188679, -0.007904), uncharged_fraction=(0.724357, 0.011936), hbond_density=(-0.402892, 0.143902), least_compact_chain=(1.129309, 0.019348))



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


def _surface(chains, probe=1.4, points=100):
    """Solvent-accessible surface (Shrake and Rupley) of the heavy atoms of the protein residues of a set of chains, in A^2."""
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.Model import Model as BModel
    from Bio.PDB.Chain import Chain as BChain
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
    ShrakeRupley(probe_radius=probe, n_points=points).compute(m, level="M"); return float(m.sasa)


def _pairs_within(ca, cb, radius=12.0):
    """Number of pairs of heavy atoms of the protein residues of two chains within ``radius`` (A)."""
    import numpy as np
    def xyz(ch): return np.array([a.coord for r in ch if r.id[0] == " " for a in r if (a.element or "").upper() not in ("H", "D")], dtype=float).reshape(-1, 3)
    A, B = xyz(ca), xyz(cb)
    if not len(A) or not len(B): return 0
    A = A[np.all((A >= B.min(0) - radius) & (A <= B.max(0) + radius), axis=1)]; B = B[np.all((B >= A.min(0) - radius) & (B <= A.max(0) + radius), axis=1)] if len(A) else B
    n = 0; r2 = radius * radius
    for i in range(0, len(A), 512):
        d = A[i:i + 512, None, :] - B[None, :, :]; n += int(((d * d).sum(-1) <= r2).sum())
    return n


def assembly_scores(rows):
    """Adds ``assembly_score`` to interface rows that hold buried_surface and the DESCRIPTORS: exp(sum of importance x z), where z is
    the descriptor standardised over the interfaces of the complex, and every descriptor but size is taken beyond size.
    The descriptors are tendencies that vary between complexes (in the 20S proteasome the less compact alpha subunits assemble
    first, against the negative weight of least_compact_chain): a score to try beside buried surface, not a replacement."""
    import math
    def z(v):
        m = sum(v) / len(v); sd = math.sqrt(sum((u - m) ** 2 for u in v) / len(v)); return [(u - m) / sd if sd > 1e-12 else 0.0 for u in v]
    ls = [math.log(max(r["buried_surface"], 1e-6)) for r in rows]; tot = [IMPORTANCE["size"] * u for u in z(ls)]
    for k in DESCRIPTORS:
        b0, b1 = SIZE_LINE[k]
        for i, u in enumerate(z([r[k] - (b0 + b1 * x) for r, x in zip(rows, ls)])): tot[i] += IMPORTANCE[k] * u
    for r, t in zip(rows, tot): r["assembly_score"] = round(math.exp(t), 6)
    return rows


def chain_interfaces(path, cutoff=5.0, min_residues_in_contact=3, min_chain_residues=20, buried_surface=False, descriptors=False):
    """Returns (chains, rows): chains = {chain id: (label, name, residues)}; rows = interfaces as dictionaries.

    With ``buried_surface`` each row also has the surface that the two chains bury, S(A) + S(B) - S(AB), in A^2.
    With ``descriptors`` each row also has the buried surface, the shares of apolar, of hot-spot (Trp, Tyr, Arg) and of uncharged
    (not Asp, Glu, Lys) residues among the residues in contact, the hydrogen bonds (N or O atom pairs within 3.5 A) per 100 A^2,
    the compactness of the less compact of the two chains (surface of the chain alone over that of a globular protein of its
    mass, 6.3 M^0.73), ``assembly_score``, their combination weighted by importance (see assembly_scores), and ``atom_pairs_12``,
    the number of pairs of heavy atoms of the two chains within 12 A: a size that also counts the atoms behind those in contact."""
    from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
    if str(path).lower().endswith(".gz"):          # files downloaded from the PDB are usually compressed
        import gzip, shutil, tempfile
        inner = os.path.splitext(os.path.basename(path))[0]
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, inner or "structure.cif")
            with gzip.open(path, "rb") as src, open(plain, "wb") as dst:
                shutil.copyfileobj(src, dst)
            return chain_interfaces(plain, cutoff, min_residues_in_contact, min_chain_residues, buried_surface, descriptors)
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
        p = pairs.setdefault((ca, cb), [0, set(), set(), {}, 0]); p[0] += 1; p[1].add(ra.id); p[2].add(rb.id)
        if descriptors:
            p[3][(ca, ra.id)] = ra.get_resname(); p[3][(cb, rb.id)] = rb.get_resname()
            if (a.element or "").upper() in ("N", "O") and (b.element or "").upper() in ("N", "O") and (a - b) <= 3.5: p[4] += 1
    order = list(nres); count = {}
    for c in order:
        count[names.get(c, "")] = count.get(names.get(c, ""), 0) + 1
    label = {}
    for c in order:
        nm = names.get(c, "")
        label[c] = nm if nm and nm != "?" and count[nm] == 1 else (f"{nm} [{c}]" if nm and nm != "?" else c)
    rows = []
    extra = {}
    for (ca, cb), (n, sa, sb, names_, hb) in sorted(pairs.items(), key=lambda kv: (order.index(kv[0][0]), order.index(kv[0][1]))):
        if len(sa) >= min_residues_in_contact and len(sb) >= min_residues_in_contact:
            rows.append(dict(protein_a=label[ca], protein_b=label[cb], chain_a=ca, chain_b=cb, residues_a=len(sa),
                             residues_b=len(sb), atom_pairs=n))
            extra[(ca, cb)] = (list(names_.values()), hb)
    if buried_surface or descriptors:
        by = {c.id: c for c in model}; alone = {}
        for r in rows:
            for c in (r["chain_a"], r["chain_b"]):
                if c not in alone: alone[c] = _surface([by[c]])
            r["buried_surface"] = round(max(0.0, alone[r["chain_a"]] + alone[r["chain_b"]] - _surface([by[r["chain_a"]], by[r["chain_b"]]])), 1)
    if descriptors:
        ratio = {c: alone[c] / (6.3 * (110.0 * nres[c]) ** 0.73) for c in alone}
        for r in rows:
            res, hb = extra[(r["chain_a"], r["chain_b"])]; m = len(res) or 1; bs = max(r["buried_surface"], 1e-6)
            r["apolar_fraction"] = round(sum(x not in POLAR_RESIDUES for x in res) / m, 4); r["hot_spot_fraction"] = round(sum(x in HOT_SPOT_RESIDUES for x in res) / m, 4)
            r["uncharged_fraction"] = round(1 - sum(x in CHARGED_RESIDUES for x in res) / m, 4); r["hbond_density"] = round(100.0 * hb / bs, 4)
            r["least_compact_chain"] = round(max(ratio[r["chain_a"]], ratio[r["chain_b"]]), 4)
            r["atom_pairs_12"] = _pairs_within(by[r["chain_a"]], by[r["chain_b"]])
        if rows: assembly_scores(rows)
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
    ap.add_argument("--buried-surface", action="store_true", help="add the column buried_surface: the solvent-accessible surface that the two "
                    "chains bury, S(A) + S(B) - S(AB), in square angstrom (Shrake and Rupley, probe 1.4 A; heavy atoms of protein residues)")
    ap.add_argument("--descriptors", action="store_true", help="add buried_surface, five descriptors of each interface (apolar_fraction, hot_spot_fraction, "
                    "uncharged_fraction, hbond_density, least_compact_chain), assembly_score (their combination weighted by how consistently each goes "
                    "with closing early in complexes of known assembly order) and atom_pairs_12 (pairs of heavy atoms of the two chains within 12 A). "
                    "Use either with pcjigsaw-analyse --score-column")
    a = ap.parse_args(argv)
    try:
        chains, rows = chain_interfaces(a.structure, a.cutoff, a.min_residues_in_contact, a.min_chain_residues, a.buried_surface, a.descriptors)
    except (ValueError, OSError) as e:
        print(f"pcjigsaw-contacts: {e}", file=sys.stderr); return 2
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["protein_a", "protein_b", "chain_a", "chain_b", "residues_a", "residues_b", "atom_pairs"] + (["buried_surface"] if a.buried_surface or a.descriptors else [])
                           + ((list(DESCRIPTORS) + ["assembly_score", "atom_pairs_12"]) if a.descriptors else []))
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
