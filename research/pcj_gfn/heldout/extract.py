"""Interface networks of the held-out complexes, from mmCIF files downloaded from the Protein Data Bank.

  for id in 1S5B 3VYT 4HI0 4IGC 3UKU 4GWP 1BXR 1KRA 2NS1 1D09; do
    curl -fsSL -O https://files.rcsb.org/download/$id.cif.gz; curl -fsSL -O https://files.rcsb.org/download/$id-assembly1.cif.gz; done
  gunzip *.gz;  python3 extract.py <folder with the .cif files> networks.json

Interfaces: heavy atoms within 5 A, at least three residues in contact on each chain (pcjigsaw.contacts, as pcjigsaw-contacts).
4IGC has no separate assembly file; its deposited file holds two polymerases, of which the first (chains A, B, C, D, E, X) is used.
The structure files are not kept in the repository; networks.json holds the tables derived from them."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from pcjigsaw.contacts import chain_interfaces, _names_from_mmcif
D = sys.argv[1]; out = {}
for f in sorted(os.listdir(D)):
    if not f.endswith(".cif"): continue
    try:
        chains, rows = chain_interfaces(os.path.join(D, f))
    except Exception as e:
        print(f, "ERROR", repr(e)[:200]); continue
    out[f] = dict(chains={c: dict(name=v[1], residues=v[2]) for c, v in chains.items()}, interfaces=[dict(a=r["chain_a"], b=r["chain_b"], atom_pairs=r["atom_pairs"], ra=r["residues_a"], rb=r["residues_b"]) for r in rows])
    print(f, len(chains), "chains,", len(rows), "interfaces"); 
    for c, v in chains.items(): print("    ", c, v[2], (v[1] or "")[:60])
json.dump(out, open(sys.argv[2], "w"), indent=1)
