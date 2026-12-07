"""One complex across large evolutionary distances.  Rules fixed before the calculation:
 1. the Weisfeiler-Lehman distance grows with evolutionary distance, and members of one family are closer to each other than to
    any unrelated complex;
 2. the order of the sizes of corresponding interfaces is preserved between species (Spearman correlation above 0);
 3. interfaces present in only one of two species are smaller than the interfaces present in both.
Families.  20S proteasome: Thermoplasma acidophilum 1PMA (archaeon), Rhodococcus erythropolis 1Q5Q (bacterium; the 28 chains are
assembly 2, built with assemble.py), yeast 1RYP, cattle 1IRU, man 4R3O.  RNA polymerase: Escherichia coli 4IGC (first polymerase
of the crystal), Thermus thermophilus 1IW7, Sulfolobus shibatae 2WAQ (archaeon), yeast polymerase II 1WCM.
Corresponding subunits: by chain where the files use the same order (the three eukaryotic proteasomes: A-G alpha1-alpha7,
H-N beta1-beta7, and the second half likewise; the two bacterial polymerases by protein name; archaeal and yeast polymerase by
the homology Rpo1N+Rpo1C = Rpb1, Rpo2 = Rpb2, Rpo3 = Rpb3, Rpo4 = Rpb4, Rpo5 = Rpb5, Rpo6 = Rpb6, Rpo7 = Rpb7, Rpo8 = Rpb8,
Rpo10 = Rpb10, Rpo11 = Rpb11, Rpo12 = Rpb12; the two ureases and the two haemoglobins by chain).  Rules 2 and 3 are
read on the subunits that have a counterpart in the other species.  Also: the mean size of the three kinds of interface of the proteasome;
haemoglobin of man (2HHB, deoxy) and of the shark Mustelus griseus (1GCV, deoxy; 1GCW, with carbon monoxide).

  python3 evolution_test.py   ->  evolution_test.json"""
import sys, os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, compare_complexes
from scipy.stats import spearmanr, mannwhitneyu

def model(d, tag, use=None):
    ch = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch]
    return Model([tag + ":" + c for c in ch], [(tag + ":" + a, tag + ":" + b) for a, b, _ in E], scores={frozenset((tag + ":" + a, tag + ":" + b)): s for a, b, s in E})

def sizes(d, to, use=None):
    """Interface sizes between kinds of subunit: `to` sends a chain to its kind (None: left out); sizes of the same pair of kinds are added
    over the copies and divided by the number of copies of the pair."""
    out = {}; n = {}
    for e in d["interfaces"]:
        if use is not None and not (e["a"] in use and e["b"] in use): continue
        a, b = to(e["a"]), to(e["b"])
        if a is None or b is None or a == b: continue
        k = frozenset((a, b)); out[k] = out.get(k, 0) + e["atom_pairs"]; n[k] = n.get(k, 0) + 1
    return out

def pair_rules(s1, s2):
    k1 = {x for k in s1 for x in k}; k2 = {x for k in s2 for x in k}; s1 = {k: v for k, v in s1.items() if k <= k2}; s2 = {k: v for k, v in s2.items() if k <= k1}   # subunits with a counterpart
    both = sorted(set(s1) & set(s2), key=sorted); only1 = [s1[k] for k in set(s1) - set(s2)]; only2 = [s2[k] for k in set(s2) - set(s1)]
    rho = float(spearmanr([s1[k] for k in both], [s2[k] for k in both])[0]) if len(both) > 2 else None
    # rule 3: an interface of one species only against the shared interfaces of the same species: share of comparisons in which it is the smaller
    lo = sum(x < s1[k] for x in only1 for k in both) + sum(x < s2[k] for x in only2 for k in both); tot = (len(only1) + len(only2)) * len(both)
    return dict(interfaces_in_both=len(both), only_in_first=len(only1), only_in_second=len(only2), spearman_of_sizes=rho,
                share_of_comparisons_in_which_the_unshared_interface_is_smaller=(lo / tot if tot else None), comparisons=tot,
                median_shared=[sorted(s1[k] for k in both)[len(both) // 2], sorted(s2[k] for k in both)[len(both) // 2]] if both else None, unshared_first=sorted(only1), unshared_second=sorted(only2))

def run(new, held, species, pilot, q5q):
    PROT = {"1PMA": new["1PMA-assembly1.cif"], "1Q5Q": q5q, "1RYP": new["1RYP-assembly1.cif"], "1IRU": new["1IRU-assembly1.cif"], "4R3O": new["4R3O-assembly1.cif"]}
    POL = {"4IGC": (held["4IGC.cif"], ["A", "B", "C", "D", "E", "X"]), "1IW7": (new["1IW7-assembly1.cif"], None), "2WAQ": (new["2WAQ-assembly1.cif"], None), "1WCM": (new["1WCM-assembly1.cif"], None)}
    M = {k: model(d, k) for k, d in PROT.items()}; M.update({k: model(d, k, u) for k, (d, u) in POL.items()})
    HF = {"1S5B": ("1S5B.cif", None), "3VYT": ("3VYT-assembly1.cif", None), "4HI0": ("4HI0.cif", None), "3UKU": ("3UKU.cif", None), "4GWP": ("4GWP.cif", None),
          "1BXR": ("1BXR.cif", None), "1KRA": ("1KRA-assembly1.cif", None), "2NS1": ("2NS1-assembly1.cif", None), "1D09": ("1D09-assembly1.cif", None)}
    O = {k: model(held[f], k, u) for k, (f, u) in HF.items()}
    for p, d in pilot.items():
        names = [p + ":" + c for c in d["chains"]]; E = [(names[e["i"]], names[e["j"]], e["atom_pairs"]) for e in d["interfaces"]]; O[p] = Model(names, [(a, b) for a, b, _ in E], scores={frozenset((a, b)): s for a, b, s in E})
    O["2UBP"] = model(species["2UBP-assembly2 (built from 2UBP.cif)"], "2UBP")
    FAM = {"proteasome": list(PROT), "polymerase": list(POL)}; ALL = {**M, **O}; D = {}; MATCH = {}
    for a, b in itertools.combinations(ALL, 2):
        if a in M or b in M:
            r = compare_complexes(ALL[a], ALL[b]); D[a + "|" + b] = r["relative_distance"]; D[b + "|" + a] = r["relative_distance"]
            if a in M and b in M: MATCH[a + "|" + b] = [(x["subunit"].split(":")[1], x["partner"].split(":")[1]) for x in r["matched"]]
    out = dict(relative_distance={k: v for k, v in D.items() if k.split("|")[0] in M and k.split("|")[1] in M and k.split("|")[0] < k.split("|")[1]})
    near = {}
    for f, mem in FAM.items():
        for a in mem:
            inside = {b: D[a + "|" + b] for b in mem if b != a}; outside = {b: D[a + "|" + b] for b in ALL if b not in mem}
            nb = min(outside, key=outside.get); near[a] = dict(family=f, farthest_of_the_family=[max(inside, key=inside.get), max(inside.values())], nearest_of_the_family=[min(inside, key=inside.get), min(inside.values())],
                                                             nearest_outside=[nb, outside[nb]], family_members_closer_than_any_outside=sum(v < outside[nb] for v in inside.values()), family_members=len(inside))
    out["nearest"] = near
    # kinds of subunit
    ring = lambda c: c.split("-")[0]
    euk = {c: k for c, k in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ12", [f"alpha{i}" for i in range(1, 8)] + [f"beta{i}" for i in range(1, 8)] + [f"alpha{i}'" for i in range(1, 8)] + [f"beta{i}'" for i in range(1, 8)])}
    ab = {"1PMA": {c: ("alpha" if v["residues"] > 210 else "beta") for c, v in PROT["1PMA"]["chains"].items()}, "1Q5Q": {c: ("alpha" if "alpha" in v["name"] else "beta") for c, v in PROT["1Q5Q"]["chains"].items()}}
    for k in ("1RYP", "1IRU", "4R3O"): ab[k] = {c: ("alpha" if euk[c].startswith("alpha") else "beta") for c in PROT[k]["chains"]}
    pol = {"4IGC": {c: v["name"] for c, v in held["4IGC.cif"]["chains"].items() if c in "ABCDEX"}, "1IW7": {c: v["name"] for c, v in new["1IW7-assembly1.cif"]["chains"].items()}}
    out["chain_names"] = {k: pol[k] for k in pol}
    same = {}
    for k, mm in MATCH.items():
        a, b = k.split("|")
        if a in ab and b in ab: same[k] = [sum(ab[a][x] == ab[b][y] for x, y in mm), len(mm), "alpha or beta"]
        if a in ("1RYP", "1IRU", "4R3O") and b in ("1RYP", "1IRU", "4R3O"): same[k] += [sum(euk[x].rstrip("'") == euk[y].rstrip("'") for x, y in mm), "same of the fourteen proteins"]
    out["matched_to_the_same_kind"] = same; out["matching"] = MATCH
    # rules 2 and 3
    R = {}
    for a, b in (("1IRU", "4R3O"), ("1RYP", "1IRU"), ("1RYP", "4R3O")): R[a + "|" + b] = pair_rules(sizes(PROT[a], lambda c: euk[c]), sizes(PROT[b], lambda c: euk[c]))
    arch = {"A": "Rpb1", "C": "Rpb1", "B": "Rpb2", "D": "Rpb3", "F": "Rpb4", "H": "Rpb5", "K": "Rpb6", "E": "Rpb7", "G": "Rpb8", "N": "Rpb10", "L": "Rpb11", "P": "Rpb12", "Q": "Rpo13"}
    yeast = {c: "Rpb%d" % (i + 1) for i, c in enumerate("ABCDEFGHIJKL")}
    R["2WAQ|1WCM"] = pair_rules(sizes(new["2WAQ-assembly1.cif"], arch.get), sizes(new["1WCM-assembly1.cif"], yeast.get))
    bk = lambda names: (lambda c: None if c not in names else {"A": "alpha", "B": "alpha'", "C": "beta", "D": "beta'", "E": "omega", "X": "sigma", "F": "sigma"}[c])
    R["4IGC|1IW7"] = pair_rules(sizes(held["4IGC.cif"], bk("ABCDEX")), sizes(new["1IW7-assembly1.cif"], bk("ABCDEF")))
    kb = {"4IGC": {"A": "alpha", "B": "alpha", "C": "beta", "D": "beta'", "E": "omega", "X": "sigma"}, "1IW7": {"A": "alpha", "B": "alpha", "C": "beta", "D": "beta'", "E": "omega", "F": "sigma"}}
    same["4IGC|1IW7"] = [sum(kb["4IGC"][x] == kb["1IW7"][y] for x, y in MATCH["4IGC|1IW7"]), 6, "same protein"]
    hom = {"2WAQ": arch, "1WCM": yeast}; same["1WCM|2WAQ" if "1WCM|2WAQ" in MATCH else "2WAQ|1WCM"] = [sum(hom[k.split("|")[0]][x] == hom[k.split("|")[1]][y] for k in MATCH if set(k.split("|")) == {"2WAQ", "1WCM"} for x, y in MATCH[k]), "of the subunits of the first", "homologous protein"]
    out["chain_names"]["2WAQ"] = {c: v["name"] for c, v in new["2WAQ-assembly1.cif"]["chains"].items()}; out["chain_names"]["1WCM"] = {c: v["name"] for c, v in new["1WCM-assembly1.cif"]["chains"].items()}
    ch = lambda c: c
    R["1KRA|2UBP"] = pair_rules(sizes(held["1KRA-assembly1.cif"], ch), sizes(species["2UBP-assembly2 (built from 2UBP.cif)"], ch))
    hb = {"chains": {c: 0 for c in pilot["2QSP"]["chains"]}, "interfaces": [dict(a=pilot["2QSP"]["chains"][e["i"]], b=pilot["2QSP"]["chains"][e["j"]], atom_pairs=e["atom_pairs"]) for e in pilot["2QSP"]["interfaces"]]}
    R["2QSP|2HHB"] = pair_rules(sizes(hb, ch), sizes(species["2HHB.cif"], ch))
    R["2HHB|1GCV"] = pair_rules(sizes(species["2HHB.cif"], ch), sizes(new["1GCV-assembly1.cif"], ch))            # man and shark, both deoxy
    state = pair_rules(sizes(new["1GCV-assembly1.cif"], ch), sizes(new["1GCW-assembly1.cif"], ch))               # one species, two states: not a pair of species
    hbm = {"2QSP": O["2QSP"], "2HHB": model(species["2HHB.cif"], "2HHB"), "1GCV": model(new["1GCV-assembly1.cif"], "1GCV"), "1GCW": model(new["1GCW-assembly1.cif"], "1GCW")}
    out["haemoglobin"] = dict(sizes={k: {"-".join(sorted(e)): v for e, v in sizes(d, ch).items()} for k, d in (("2HHB, man, deoxy", species["2HHB.cif"]), ("1GCV, shark, deoxy", new["1GCV-assembly1.cif"]), ("1GCW, shark, with CO", new["1GCW-assembly1.cif"]), ("2QSP, cattle", hb))},
                              shark_deoxy_against_shark_with_CO=state, relative_distance={a + "|" + b: compare_complexes(hbm[a], hbm[b])["relative_distance"] for a, b in itertools.combinations(hbm, 2)},
                              nearest_other_complex={a: min(((b, compare_complexes(hbm[a], ALL[b])["relative_distance"]) for b in ALL if b != "2QSP"), key=lambda x: x[1]) for a in ("2HHB", "1GCV", "1GCW")},
                              man_and_shark_matched_to_the_same_kind=sum(x["subunit"][-1] in "AC" and x["partner"][-1] in "AC" or x["subunit"][-1] in "BD" and x["partner"][-1] in "BD" for x in compare_complexes(hbm["2HHB"], hbm["1GCV"])["matched"]))
    rh = [v["spearman_of_sizes"] for v in R.values()]; lo = sum(round(v["share_of_comparisons_in_which_the_unshared_interface_is_smaller"] * v["comparisons"]) for v in R.values() if v["comparisons"]); tot = sum(v["comparisons"] for v in R.values())
    un = [(x, v["median_shared"][0]) for v in R.values() for x in v["unshared_first"]] + [(x, v["median_shared"][1]) for v in R.values() for x in v["unshared_second"]]
    out["rules_2_and_3_summary"] = dict(pairs=len(R), spearman_min=min(rh), spearman_max=max(rh), pairs_with_spearman_above_0=sum(x > 0 for x in rh), unshared_interfaces=len(un), unshared_below_the_median_of_the_shared=sum(x < m for x, m in un),
                                        share_of_comparisons_in_which_the_unshared_interface_is_smaller=lo / tot)
    # the three kinds of interface of the proteasome: mean size, relative to the mean of all interfaces
    cls = {}
    for k, d in PROT.items():
        s = {"alpha-alpha": [], "alpha-beta": [], "beta-beta": []}
        for e in d["interfaces"]: s["-".join(sorted((ab[k][e["a"]], ab[k][e["b"]])))].append(e["atom_pairs"])
        cls[k] = {c: dict(interfaces=len(v), mean=sum(v) / len(v)) for c, v in s.items()}; cls[k]["alpha-alpha over beta-beta"] = cls[k]["alpha-alpha"]["mean"] / cls[k]["beta-beta"]["mean"]; cls[k]["alpha-alpha over alpha-beta"] = cls[k]["alpha-alpha"]["mean"] / cls[k]["alpha-beta"]["mean"]
    out["proteasome_interfaces_by_kind"] = cls
    out["rules_2_and_3"] = R
    return out, pol

if __name__ == "__main__":
    new = json.load(open(os.path.join(HERE, "evolution_networks.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); species = json.load(open(os.path.join(HERE, "species_networks.json")))
    pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); PIL = ["1A0R", "1IKN", "1VCB", "2AZE", "2E9X", "1KF6", "2BQ1", "2QSP", "3FH6"]
    r, pol = run({k: v for k, v in new.items() if not k.startswith("1Q5Q-assembly2")}, held, species, {p: pilot[p] for p in PIL}, new["1Q5Q-assembly2 (built from 1Q5Q.cif)"])
    json.dump(r, open(os.path.join(HERE, "evolution_test.json"), "w"), indent=1)
    for k in ("relative_distance", "nearest", "matched_to_the_same_kind", "rules_2_and_3", "rules_2_and_3_summary", "proteasome_interfaces_by_kind", "haemoglobin"):
        print(k)
        for a, b in r[k].items(): print("   ", a, round(b, 3) if isinstance(b, float) else b)
