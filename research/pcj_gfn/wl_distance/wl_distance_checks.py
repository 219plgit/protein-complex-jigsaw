"""Checks of the Weisfeiler-Lehman distance of pcjigsaw-analyse --compare (Supplementary Section S12).

  1. a complex against itself with the subunits renamed and reordered: distance 0
  2. the prism against K3,3 (Proposition S8): distance 0, although the two differ: the limit of the refinement
  3. 7ARC against 7ARC with k interfaces removed at random: the distance grows with k
  4. the distance between the example complexes of examples/analyse
  5. two models of one complex compared by name: eIF3 from the literature against eIF3 from AlphaFold 3; 7ARC against 7ARC with
     interfaces removed (how often a subunit finds itself as its most alike partner)

  python3 wl_distance_checks.py     ->  wl_distance_checks.json
"""
import os, sys, json, random
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..", ".."); sys.path.insert(0, os.path.join(ROOT, "src"))
from pcjigsaw.analyse import Model, read_model, compare_complexes, wl_distance, _dist

EX = os.path.join(ROOT, "examples", "analyse")
arc = read_model(os.path.join(ROOT, "research", "results", "7arc_contacts_annotated.csv"), columns=("chain_a", "chain_b"), score_column="atom_pairs")
models = {"haemoglobin (2QSP)": read_model(os.path.join(EX, "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs"),
          "eIF3 core, literature": read_model(os.path.join(EX, "eif3_interactions.csv")),
          "eIF3 core, AlphaFold 3": read_model(os.path.join(EX, "eif3_af3_interactions.csv"), score_column="interface_residues"),
          "VAMP2 seating model": read_model(os.path.join(EX, "vamp2_interactions.csv")),
          "7ARC": arc}
out = {}; rng = random.Random(0)

def renamed(m):
    order = list(m.names); rng.shuffle(order); new = {x: f"s{i}" for i, x in enumerate(order)}
    return Model([new[x] for x in order], [(new[a], new[b]) for a, b in m.interfaces], scores={frozenset((new[a], new[b])): m.scores[frozenset((a, b))] for a, b in m.interfaces if frozenset((a, b)) in m.scores})

out["renamed_copy"] = {k: wl_distance(m, renamed(m))["distance"] for k, m in models.items()}
prism = Model(list("abcdef"), [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "d"), ("a", "d"), ("b", "e"), ("c", "f")])
k33 = Model(list("abcdef"), [(x, y) for x in "abc" for y in "def"])
out["prism_against_K33"] = wl_distance(prism, k33)["distance"]
rows = []
for k in (1, 2, 4, 8, 16, 32):
    ds = []
    same = []
    for _ in range(40):
        gone = set(rng.sample(range(len(arc.interfaces)), k)); keep = [e for i, e in enumerate(arc.interfaces) if i not in gone]
        other = Model(list(arc.names), keep, scores={frozenset(e): arc.scores[frozenset(e)] for e in keep}); w = wl_distance(arc, other); C = w["cost"]
        zero = [0.0] * 6; big = sum(p * _dist(u, zero) for p, u in zip(w["stationary"][0], w["labels"][0])) + sum(p * _dist(u, zero) for p, u in zip(w["stationary"][1], w["labels"][1]))
        ds.append(w["distance"] / big); same.append(sum(1 for i in range(len(C)) if min(range(len(C)), key=lambda j: C[i][j]) == i) / len(C))
    ds.sort(); rows.append(dict(interfaces_removed=k, of=len(arc.interfaces), draws=len(ds), mean=sum(ds) / len(ds), smallest=ds[0], largest=ds[-1], subunits_nearest_to_themselves=sum(same) / len(same)))
out["7ARC_with_interfaces_removed"] = rows
names = list(models); out["between_examples"] = {a: {b: round(compare_complexes(models[a], models[b])["relative_distance"], 3) for b in names} for a in names}
r = compare_complexes(models["eIF3 core, literature"], models["eIF3 core, AlphaFold 3"])
b = r["by_name"]
out["eIF3_literature_against_AlphaFold3"] = dict(distance=r["distance"], relative_distance=r["relative_distance"], interfaces_in_both=b["interfaces_in_both"], interfaces_only_in_AlphaFold3=b["interfaces_only_in_the_other"],
                                                 intermediates=b["intermediates"], change_of_surroundings=b["change_of_surroundings"])
json.dump(out, open(os.path.join(HERE, "wl_distance_checks.json"), "w"), indent=1); print(json.dumps(out, indent=1))
