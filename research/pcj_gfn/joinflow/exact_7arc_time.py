"""Exact calculation on 7ARC with the weight of the article and with the join weight "time": log Z, effective number of trees, and
the supports of the modules of complex I known from experiment.
  python3 exact_7arc_time.py   ->  results/exact_7ARC_time.json   (about two minutes)"""
import sys, os, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, analyse
rows = list(csv.DictReader(open(os.path.join(HERE, "7arc_contacts_annotated.csv")))); names = sorted({r[k] for r in rows for k in ("protein_a", "protein_b")})
E = [(r["protein_a"], r["protein_b"]) for r in rows]; sc = {frozenset(e): int(r["atom_pairs"]) for e, r in zip(E, rows)}
sets = {"N core": ["24 kDa", "51 kDa", "75 kDa", "B8"], "V1+V2+S1": ["24 kDa", "51 kDa", "75 kDa"], "Q core": ["ND7", "ND9", "PSST", "TYKY"], "Q module": ["ND7", "ND9", "PSST", "TYKY", "B13"],
        "N core + Q module": ["24 kDa", "51 kDa", "75 kDa", "B8", "ND7", "ND9", "PSST", "TYKY", "B13"]}
out = {}
for jw in ("interfaces", "time"):
    o = analyse(Model(names, E, scores=sc, join_weight=jw), intermediates=list(sets.values())); m = o["modular"]
    out[jw] = dict(log_Z=m["log_Z_with_scores"], assembly_trees=m["assembly_trees"], effective_share_of_trees=m["effective_number_of_trees_with_scores"] / m["assembly_trees"],
                   supports={k: dict(equal_trees=x["modular"]["support"], with_scores=x["modular"]["support_with_scores"]) for k, x in zip(sets, o["intermediates"])})
json.dump(out, open(os.path.join(HERE, "results", "exact_7ARC_time.json"), "w"), indent=1); print(json.dumps(out, indent=1))
