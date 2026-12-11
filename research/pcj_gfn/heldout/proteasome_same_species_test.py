"""The noise floor of the distance between interface networks: two independent structures of the 20S proteasome of one species.

A control for proteasome_species_test.py.  A second structure of the human proteasome (5LE5, 1.8 A; the first is 4R3O) and a second of
the yeast proteasome (5CZ4, 2.3 A; the first is 1RYP), each from another laboratory and crystal.  Question, written before the
calculation: is the distance between two structures of one species below the smallest distances between species (cattle and man
0.0025; mouse and man 0.006)?  If it is not, those small distances are within the noise of structure determination.
  python3 proteasome_same_species_test.py [STRUCTURES_DIR]   ->  proteasome_same_species.json (networks; needs the structures once),
                                                                 proteasome_same_species_test.json, proteasome_same_species_test.txt"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); sys.path.insert(0, HERE)
from pcjigsaw.analyse import compare_complexes
from proteasome_species_test import model
NEW = {"5LE5": ("Homo sapiens", "4R3O"), "5CZ4": ("Saccharomyces cerevisiae", "1RYP")}
if __name__ == "__main__":
    np_ = os.path.join(HERE, "proteasome_same_species.json")
    if len(sys.argv) > 1:
        from pcjigsaw.contacts import chain_interfaces
        from proteasome_species_networks import seqs
        net = {}
        for pdb, (sp, _) in NEW.items():
            f = os.path.join(sys.argv[1], pdb + "-assembly1.cif"); chains, rows = chain_interfaces(f); net[pdb] = dict(species=sp, chains=list(chains), interfaces=[dict(a=r["chain_a"], b=r["chain_b"], atom_pairs=r["atom_pairs"]) for r in rows], sequences=seqs(f))
        json.dump(net, open(np_, "w"), indent=1)
    net = json.load(open(np_)); D = json.load(open(os.path.join(HERE, "proteasome_species.json"))); ref = json.load(open(os.path.join(HERE, "proteasome_species_test.json")))["pairs"]; L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}
    M = {p: model(D[p], p) for p in D}
    for pdb, (sp, twin) in NEW.items():
        m = model(net[pdb], pdb); d = {p: compare_complexes(m, M[p])["relative_distance"] for p in D}; shared = len(set(net[pdb]["sequences"]) & set(D[twin]["sequences"]))
        res[pdb] = dict(species=sp, chains=len(net[pdb]["chains"]), interfaces=len(net[pdb]["interfaces"]), interfaces_of_the_first_structure=len(D[twin]["interfaces"]), same_species_structure=twin, distance_to_the_same_species=d[twin], distance_to_each_species={D[p]["species"]: v for p, v in d.items()})
        out(f"{pdb} ({sp}; {len(net[pdb]['interfaces'])} interfaces, {len(D[twin]['interfaces'])} in {twin}): distance to {twin} {d[twin]:.4f}")
        for p, v in sorted(d.items(), key=lambda kv: kv[1]): out(f"      {D[p]['species']:32s} {v:.4f}")
    small = {"cattle and man": ref["1IRU|4R3O"]["distance"], "mouse and man": ref["3UNE|4R3O"]["distance"], "mouse and cattle": ref["3UNE|1IRU"]["distance"], "yeast and man": ref["1RYP|4R3O"]["distance"]}
    res["distances_between_species_for_comparison"] = small; res["largest_distance_between_two_structures_of_one_species"] = max(v["distance_to_the_same_species"] for v in res.values() if isinstance(v, dict) and "distance_to_the_same_species" in v)
    out("between species, for comparison: " + ", ".join(f"{k} {v:.4f}" for k, v in small.items()))
    # the correlation of proteasome_species_test.py with every distance below the floor set equal to the floor
    import itertools, random
    from early_strong_test import spearman
    floor = res["largest_distance_between_two_structures_of_one_species"]; wl = {tuple(k.split("|")): max(v["distance"], floor) for k, v in ref.items()}; div = {tuple(k.split("|")): v["sequence_divergence"] for k, v in ref.items()}; P = list(D)
    def mantel(group, n=9999, seed=1):
        pairs = list(itertools.combinations(group, 2)); g = lambda t, a, b: t[(a, b)] if (a, b) in t else t[(b, a)]; obs = spearman([g(wl, *p) for p in pairs], [g(div, *p) for p in pairs]); rng = random.Random(seed); ge = 0
        for _ in range(n):
            perm = group[:]; rng.shuffle(perm); mp = dict(zip(group, perm))
            if spearman([g(wl, mp[a], mp[b]) for a, b in pairs], [g(div, *p) for p in pairs]) >= obs - 1e-12: ge += 1
        return dict(pairs=len(pairs), below_the_floor=sum(g(wl, *p) <= floor + 1e-12 for p in pairs), spearman=obs, permutation_p=(ge + 1) / (n + 1))
    res["with_distances_below_the_floor_set_equal"] = dict(floor=floor)
    for label, group in (("all eleven species", P), ("six eukaryotes", [p for p in P if D[p]["domain"] == "eukaryote"]), ("five prokaryotes", [p for p in P if D[p]["domain"] != "eukaryote"])):
        r = mantel(group); res["with_distances_below_the_floor_set_equal"][label] = r; out(f"floor {floor:.4f}: {label:20s} pairs {r['pairs']:3d} ({r['below_the_floor']} at the floor)  Spearman {r['spearman']:+.2f}  permutation p {r['permutation_p']:.4f}")
    json.dump(res, open(os.path.join(HERE, "proteasome_same_species_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_same_species_test.txt"), "w").write("\n".join(L) + "\n")
