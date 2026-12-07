"""One complex in two species: is the Weisfeiler-Lehman distance between them smaller than to any other complex, and does the
matching by interface pattern pair each subunit with a subunit of the same kind?  Rule fixed before the calculation.
Pairs: urease of K. aerogenes (1KRA) and B. pasteurii (2UBP); haemoglobin of cattle (2QSP) and man (2HHB).
Other complexes: the ten held-out and the nine pilot complexes.  Also: the two polymerases in the crystal of 4IGC.

  python3 species_test.py   ->  species_test.json     (species_networks.json: 2HHB from extract.py; the trimer of 2UBP, which the
                                                        deposited file defines as its assembly 2, from assemble.py 2UBP.cif 2)"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, compare_complexes

def model(d, use=None):
    ch = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch]
    return Model(ch, [(a, b) for a, b, _ in E], scores={frozenset((a, b)): s for a, b, s in E})

def run(held, species, pilot):
    HF = {"1S5B": ("1S5B.cif", None), "3VYT": ("3VYT-assembly1.cif", None), "4HI0": ("4HI0.cif", None), "4IGC": ("4IGC.cif", ["A", "B", "C", "D", "E", "X"]), "3UKU": ("3UKU.cif", None), "4GWP": ("4GWP.cif", None),
          "1BXR": ("1BXR.cif", None), "1KRA": ("1KRA-assembly1.cif", None), "2NS1": ("2NS1-assembly1.cif", None), "1D09": ("1D09-assembly1.cif", None)}
    M = {k: model(held[f], use) for k, (f, use) in HF.items()}
    for p, d in pilot.items():
        names = d["chains"]; E = [(names[e["i"]], names[e["j"]], e["atom_pairs"]) for e in d["interfaces"]]; M[p] = Model(names, [(a, b) for a, b, _ in E], scores={frozenset((a, b)): s for a, b, s in E})
    M["2UBP"] = model(species["2UBP-assembly2 (built from 2UBP.cif)"]); M["2HHB"] = model(species["2HHB.cif"])
    KIND = {"1KRA": {"A": "gamma", "B": "beta", "C": "alpha"}, "2UBP": {"A": "gamma", "B": "beta", "C": "alpha"}, "2QSP": {"A": "alpha", "C": "alpha", "B": "beta", "D": "beta"}, "2HHB": {"A": "alpha", "C": "alpha", "B": "beta", "D": "beta"}}
    out = {}
    for a, b in (("1KRA", "2UBP"), ("2QSP", "2HHB")):
        r = compare_complexes(M[a], M[b]); same = sum(KIND[a][x["subunit"].split("-")[0]] == KIND[b][x["partner"].split("-")[0]] for x in r["matched"])
        others = {k: None for k in M if k not in (a, b)}; da = {k: compare_complexes(M[a], M[k])["relative_distance"] for k in others}; db = {k: compare_complexes(M[b], M[k])["relative_distance"] for k in others}
        na = min(da, key=da.get); nb = min(db, key=db.get)
        out[f"{a}|{b}"] = dict(relative_distance=r["relative_distance"], interfaces=r["interfaces"], subunits=len(r["matched"]), matched_to_the_same_kind=same,
                               nearest_other_to_first=[na, da[na]], nearest_other_to_second=[nb, db[nb]], closer_than_to_any_other=bool(r["relative_distance"] < min(da[na], db[nb])), other_complexes=len(others),
                               matching=[(x["subunit"], x["partner"]) for x in r["matched"]])
    m1 = model(held["4IGC.cif"], ["A", "B", "C", "D", "E", "X"]); m2 = model(held["4IGC.cif"], ["F", "G", "H", "I", "J", "Y"]); r = compare_complexes(m1, m2); nm = {c: v["name"] for c, v in held["4IGC.cif"]["chains"].items()}
    out["4IGC, the two polymerases of the crystal"] = dict(relative_distance=r["relative_distance"], interfaces=r["interfaces"], subunits=6, matched_to_the_same_kind=sum(nm[x["subunit"]] == nm[x["partner"]] for x in r["matched"]))
    return out

if __name__ == "__main__":
    held = json.load(open(os.path.join(HERE, "networks.json"))); species = json.load(open(os.path.join(HERE, "species_networks.json")))
    pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); PIL = ["1A0R", "1IKN", "1VCB", "2AZE", "2E9X", "1KF6", "2BQ1", "2QSP", "3FH6"]
    r = run(held, species, {p: pilot[p] for p in PIL}); json.dump(r, open(os.path.join(HERE, "species_test.json"), "w"), indent=1)
    for k, v in r.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
