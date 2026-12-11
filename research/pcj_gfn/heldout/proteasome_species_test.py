"""Does the distance between the interface networks of one complex in two species grow with their evolutionary distance?

The 20S proteasome of eleven species: three archaea, two bacteria and six eukaryotes (proteasome_species.json; six of the structures
were added for this test).  Hypothesis, written before the calculation: over the pairs of species, the Weisfeiler-Lehman distance
between the two interface networks (pcjigsaw-analyse --compare, relative distance) rises with the sequence divergence of the subunits.
Sequence divergence of two species: one minus the mean, over the different subunits of each species, of the highest sequence identity
to a subunit of the other (global alignment, BLOSUM62, gap opening -10, extension -0.5; identity = identical positions over the
length of the shorter sequence); the two directions are averaged.
Test: Spearman correlation over the 55 pairs, with a permutation test in which the species are relabelled (Mantel test, 9,999
permutations; the pairs are not independent).  Also within the six eukaryotes (15 pairs), which share one architecture of fourteen
different subunits, and within the five prokaryotes (10 pairs).

  python3 proteasome_species_test.py   ->  proteasome_species_test.json, proteasome_species_test.txt"""
import sys, os, json, itertools, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, compare_complexes
from early_strong_test import spearman
from Bio import Align
from Bio.Align import substitution_matrices

def model(d, tag): return Model([tag + ":" + c for c in d["chains"]], [(tag + ":" + e["a"], tag + ":" + e["b"]) for e in d["interfaces"]], scores={frozenset((tag + ":" + e["a"], tag + ":" + e["b"])): e["atom_pairs"] for e in d["interfaces"]})

if __name__ == "__main__":
    D = json.load(open(os.path.join(HERE, "proteasome_species.json"))); P = list(D); al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5; al.mode = "global"
    def ident(x, y):
        a = al.align(x, y)[0]; return sum(1 for (s0, e0), (s1, e1) in zip(*a.aligned) for i in range(e0 - s0) if x[s0 + i] == y[s1 + i]) / min(len(x), len(y))
    idc = {}
    def best(a, b): return sum(max(idc.setdefault((x, y), ident(x, y)) for y in D[b]["sequences"]) for x in D[a]["sequences"]) / len(D[a]["sequences"])
    M = {p: model(D[p], p) for p in P}; wl = {}; div = {}
    for a, b in itertools.combinations(P, 2):
        wl[(a, b)] = compare_complexes(M[a], M[b])["relative_distance"]; div[(a, b)] = 1 - (best(a, b) + best(b, a)) / 2; print(a, b, round(wl[(a, b)], 4), round(div[(a, b)], 3), flush=True)
    def mantel(group, n=9999, seed=1):
        pairs = list(itertools.combinations(group, 2)); obs = spearman([wl[p] for p in pairs], [div[p] for p in pairs]); rng = random.Random(seed); ge = 0
        for _ in range(n):
            perm = group[:]; rng.shuffle(perm); mp = dict(zip(group, perm)); x = [wl[(mp[a], mp[b])] if (mp[a], mp[b]) in wl else wl[(mp[b], mp[a])] for a, b in pairs]
            if spearman(x, [div[p] for p in pairs]) >= obs - 1e-12: ge += 1
        return dict(pairs=len(pairs), spearman=obs, permutation_p=(ge + 1) / (n + 1))
    L = []; out = lambda x: (L.append(x), print(x))[0]; res = dict(species={p: dict(species=D[p]["species"], domain=D[p]["domain"]) for p in P}, pairs={a + "|" + b: dict(distance=wl[(a, b)], sequence_divergence=div[(a, b)]) for a, b in wl})
    for label, group in (("all eleven species", P), ("six eukaryotes", [p for p in P if D[p]["domain"] == "eukaryote"]), ("five prokaryotes", [p for p in P if D[p]["domain"] != "eukaryote"])):
        r = mantel(group); res[label] = r; out(f"{label:20s} pairs {r['pairs']:3d}  Spearman {r['spearman']:+.2f}  permutation p {r['permutation_p']:.4f}")
    cls = lambda a, b: "within eukaryotes" if D[a]["domain"] == D[b]["domain"] == "eukaryote" else "within prokaryotes" if "eukaryote" not in (D[a]["domain"], D[b]["domain"]) else "prokaryote and eukaryote"; res["ranges"] = {}
    for c in ("within eukaryotes", "within prokaryotes", "prokaryote and eukaryote"):
        v = sorted(wl[p] for p in wl if cls(*p) == c); d = sorted(div[p] for p in wl if cls(*p) == c); res["ranges"][c] = dict(pairs=len(v), distance=[v[0], v[len(v) // 2], v[-1]], sequence_divergence=[d[0], d[len(d) // 2], d[-1]])
        out(f"{c:26s} pairs {len(v):3d}  distance min {v[0]:.3f} median {v[len(v) // 2]:.3f} max {v[-1]:.3f}   divergence {d[0]:.2f} to {d[-1]:.2f}")
    # the nearest complex that is not a proteasome: the polymerases and the other complexes of evolution_test.py
    import evolution_test as EV
    new = json.load(open(os.path.join(HERE, "evolution_networks.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); spn = json.load(open(os.path.join(HERE, "species_networks.json"))); pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json")))
    O = {"4IGC": EV.model(held["4IGC.cif"], "4IGC", ["A", "B", "C", "D", "E", "X"]), "1IW7": EV.model(new["1IW7-assembly1.cif"], "1IW7"), "2WAQ": EV.model(new["2WAQ-assembly1.cif"], "2WAQ"), "1WCM": EV.model(new["1WCM-assembly1.cif"], "1WCM"), "2UBP": EV.model(spn["2UBP-assembly2 (built from 2UBP.cif)"], "2UBP")}
    for k, f in {"1S5B": "1S5B.cif", "3VYT": "3VYT-assembly1.cif", "4HI0": "4HI0.cif", "3UKU": "3UKU.cif", "4GWP": "4GWP.cif", "1BXR": "1BXR.cif", "1KRA": "1KRA-assembly1.cif", "2NS1": "2NS1-assembly1.cif", "1D09": "1D09-assembly1.cif"}.items(): O[k] = EV.model(held[f], k)
    for q in ("1A0R", "1IKN", "1VCB", "2AZE", "2E9X", "1KF6", "2BQ1", "2QSP", "3FH6"):
        d = pilot[q]; names = [q + ":" + c for c in d["chains"]]; O[q] = Model(names, [(names[e["i"]], names[e["j"]]) for e in d["interfaces"]], scores={frozenset((names[e["i"]], names[e["j"]])): e["atom_pairs"] for e in d["interfaces"]})
    near = {p: min((compare_complexes(M[p], O[k])["relative_distance"], k) for k in O) for p in P}; res["nearest_other_complex"] = {p: dict(distance=v[0], complex=v[1]) for p, v in near.items()}
    res["largest_distance_between_two_proteasomes"] = max(wl.values()); res["smallest_distance_to_another_complex"] = min(v[0] for v in near.values())
    out(f"\nlargest distance between two proteasomes {max(wl.values()):.3f}; smallest distance from a proteasome to one of the {len(O)} other complexes {min(v[0] for v in near.values()):.3f}")
    out("\npairs, by sequence divergence:")
    for (a, b) in sorted(wl, key=lambda p: div[p]): out(f"  {D[a]['species']:32s} {D[b]['species']:32s} divergence {div[(a, b)]:.3f}  distance {wl[(a, b)]:.4f}")
    json.dump(res, open(os.path.join(HERE, "proteasome_species_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_species_test.txt"), "w").write("\n".join(L) + "\n")
