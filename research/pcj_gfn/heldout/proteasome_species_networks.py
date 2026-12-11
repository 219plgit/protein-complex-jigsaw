"""Interface networks and subunit sequences of the 20S proteasome of eleven species, for proteasome_species_test.py.
Interfaces: pcjigsaw.contacts.chain_interfaces on assembly 1 of each entry (heavy atoms within 5 A, at least three residues in contact
on each chain); for Rhodococcus the network of evolution_networks.json (assembly 2, built with assemble.py).  Sequences: the residues
present in the structure, one sequence for each different chain.
  python3 proteasome_species_networks.py STRUCTURES_DIR   ->  proteasome_species.json"""
import sys, os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import three_to_index, index_to_one
from pcjigsaw.contacts import chain_interfaces
SPECIES = {"1PMA": ("Thermoplasma acidophilum", "archaeon"), "1J2Q": ("Archaeoglobus fulgidus", "archaeon"), "3H4P": ("Methanocaldococcus jannaschii", "archaeon"), "1Q5Q": ("Rhodococcus erythropolis", "bacterium"),
           "2FHG": ("Mycobacterium tuberculosis", "bacterium"), "1RYP": ("Saccharomyces cerevisiae", "eukaryote"), "6QM7": ("Leishmania tarentolae", "eukaryote"), "5FMG": ("Plasmodium falciparum", "eukaryote"),
           "3UNE": ("Mus musculus", "eukaryote"), "1IRU": ("Bos taurus", "eukaryote"), "4R3O": ("Homo sapiens", "eukaryote")}
def seqs(path):
    out = set()
    for ch in next(iter(MMCIFParser(QUIET=True).get_structure("s", path))):
        s = ""
        for r in ch:
            if r.id[0] == " ":
                try: s += index_to_one(three_to_index(r.get_resname()))
                except Exception: s += "X"
        if len(s) >= 20: out.add(s)
    return sorted(out)
if __name__ == "__main__":
    sdir = sys.argv[1]; out = {}
    for pdb, (sp, dom) in SPECIES.items():
        if pdb == "1Q5Q":
            d = json.load(open(os.path.join(HERE, "evolution_networks.json")))["1Q5Q-assembly2 (built from 1Q5Q.cif)"]; ch = list(d["chains"]); I = [dict(a=e["a"], b=e["b"], atom_pairs=e["atom_pairs"]) for e in d["interfaces"]]; sq = seqs(os.path.join(sdir, "1Q5Q.cif"))
        else:
            f = os.path.join(sdir, pdb + "-assembly1.cif"); chains, rows = chain_interfaces(f); ch = list(chains); I = [dict(a=r["chain_a"], b=r["chain_b"], atom_pairs=r["atom_pairs"]) for r in rows]; sq = seqs(f)
        out[pdb] = dict(species=sp, domain=dom, chains=ch, interfaces=I, sequences=sq); print(pdb, sp, len(ch), "chains", len(I), "interfaces", len(sq), "different sequences", flush=True)
    json.dump(out, open(os.path.join(HERE, "proteasome_species.json"), "w"), indent=1)
