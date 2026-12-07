"""Held-out complexes: do interface scores improve the ranking of reported intermediates? (research/pcj_gfn/heldout)"""
import os, sys, json, math, itertools, random
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "research", "pcj_gfn", "heldout"); sys.path.insert(0, D)
import heldout_test as H, cohesion_test as C, early_strong_test as ES


def _all_trees(S, E):
    """Every assembly tree of the set S, as the set of subcomplexes of more than one chain; by explicit listing."""
    S = frozenset(S)
    if len(S) == 1: return [frozenset()]
    out = []; first = min(S); rest = sorted(S - {first})
    for k in range(len(rest)):
        for extra in itertools.combinations(rest, k):
            A = frozenset((first,) + extra); B = S - A
            if not ES.connected(A, E) or not ES.connected(B, E): continue
            if not any((a in A and b in B) or (a in B and b in A) for a, b, _ in E): continue
            out += [ta | tb | {S} for ta in _all_trees(A, E) for tb in _all_trees(B, E)]
    return out


def test_weight_on_intermediates_equals_explicit_listing():
    rng = random.Random(4)
    for _ in range(25):
        n = rng.randint(3, 6); chains = [f"c{i}" for i in range(n)]
        E = [(a, b, rng.randint(20, 900)) for a, b in sorted({tuple(sorted(rng.sample(chains, 2))) for _ in range(rng.randint(n - 1, 2 * n))})]
        if not ES.connected(chains, E): continue
        lam = rng.choice([0.0, 0.1, 0.7]); S, ix = C.supports(chains, E, lam); mean = sum(s for _, _, s in E) / len(E)
        trees = _all_trees(chains, E); full = frozenset(chains)
        def weight(t): return math.exp(lam * sum(s / mean for sub in t if sub != full for a, b, s in E if a in sub and b in sub))
        Z = sum(weight(t) for t in trees)
        for m, v in S.items():
            sub = frozenset(c for c in chains if m >> ix[c] & 1)
            if len(sub) > 1: assert abs(v - sum(weight(t) for t in trees if sub in t) / Z) < 1e-9


def test_stored_results_of_the_held_out_test():
    net = json.load(open(os.path.join(D, "networks.json"))); r = H.run(net); stored = json.load(open(os.path.join(D, "heldout_test.json")))
    s = r["summary"]["all"]; assert (s["scores_better"], s["uniform_better"], s["ties"]) == (6, 2, 2) and abs(s["sign_test_two_sided_p"] - 0.2890625) < 1e-12
    assert abs(s["mean_percentile_scores"] - stored["summary"]["all"]["mean_percentile_scores"]) < 1e-9 and round(s["mean_percentile_scores"], 2) == 0.74 and round(s["mean_percentile_uniform"], 2) == 0.69
    # where the interface network has at most two loops, scores change no rank (the loop theorem leaves little room)
    for k in ("1BXR", "3VYT"): assert r["complexes"][k]["independent_loops"] <= 2 and not r["complexes"][k]["scores_better"] and not r["complexes"][k]["uniform_better"]
    e = json.load(open(os.path.join(D, "early_strong_test.json")))["summary"]["all"]; assert (e["negative_as_predicted"], e["positive"], e["complexes"]) == (15, 2, 19)
    c = json.load(open(os.path.join(D, "calibrated_test.json"))); assert c["chosen_lambda"] == 0.02 and (c["summary"]["weighted_better"], c["summary"]["uniform_better"]) == (2, 6)


def test_distance_between_one_complex_in_two_species():
    """Urease of two bacteria is far closer than either is to any other complex; a small tetramer is not told apart (stored)."""
    from pcjigsaw.analyse import Model, wl_distance
    sp = json.load(open(os.path.join(D, "species_test.json"))); ur = sp["1KRA|2UBP"]; hb = sp["2QSP|2HHB"]
    assert ur["closer_than_to_any_other"] and ur["matched_to_the_same_kind"] == ur["subunits"] == 9 and ur["relative_distance"] < 0.01 < 0.16 < ur["nearest_other_to_first"][1]
    assert not hb["closer_than_to_any_other"] and hb["nearest_other_to_first"][0] == "2E9X" and sp["4IGC, the two polymerases of the crystal"]["matched_to_the_same_kind"] == 6
    net = json.load(open(os.path.join(D, "networks.json"))); spn = json.load(open(os.path.join(D, "species_networks.json")))
    def model(d): return Model(list(d["chains"]), [(e["a"], e["b"]) for e in d["interfaces"]], scores={frozenset((e["a"], e["b"])): e["atom_pairs"] for e in d["interfaces"]})
    a, b = model(net["1KRA-assembly1.cif"]), model(spn["2UBP-assembly2 (built from 2UBP.cif)"])
    assert len(a.interfaces) == len(b.interfaces) == 21 and {frozenset(e) for e in a.interfaces} == {frozenset(e) for e in b.interfaces}     # the same nine chains and contacts
    assert 0 < wl_distance(a, b, depth=3)["distance"] < 0.2


def test_one_complex_over_large_evolutionary_distances():
    """Proteasome and polymerase from archaea and bacteria to man: distances, order of interface sizes, unshared interfaces (stored)."""
    from pcjigsaw.analyse import Model, compare_complexes
    ev = json.load(open(os.path.join(D, "evolution_test.json"))); rd = ev["relative_distance"]; near = ev["nearest"]
    assert rd["1IRU|4R3O"] < rd["1IRU|1RYP"] < rd["1Q5Q|1RYP"] < rd["1PMA|1RYP"] < 0.03 and rd["1IW7|4IGC"] < 0.05 < rd["1WCM|2WAQ"] < 0.08
    assert all(v["family_members_closer_than_any_outside"] == 4 for v in near.values() if v["family"] == "proteasome")
    assert ev["matched_to_the_same_kind"]["1RYP|4R3O"][3] == 28 and ev["matched_to_the_same_kind"]["4IGC|1IW7"][0] == 6
    su = ev["rules_2_and_3_summary"]; assert su["pairs_with_spearman_above_0"] == su["pairs"] == 8 and su["unshared_below_the_median_of_the_shared"] == su["unshared_interfaces"] == 12
    pk = ev["proteasome_interfaces_by_kind"]; assert pk["1Q5Q"]["alpha-alpha over alpha-beta"] < 1.1 < 2.5 < pk["1RYP"]["alpha-alpha over alpha-beta"] < 3 < pk["1PMA"]["alpha-alpha over alpha-beta"]
    hb = ev["haemoglobin"]; assert hb["relative_distance"]["2HHB|1GCV"] < 0.01 < 0.04 < hb["nearest_other_complex"]["1GCV"][1] and hb["man_and_shark_matched_to_the_same_kind"] == 4
    net = json.load(open(os.path.join(D, "evolution_networks.json")))                                  # one distance computed afresh: the two bacterial polymerases
    def model(d, tag, use=None):
        ch = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch]
        return Model([tag + c for c in ch], [(tag + a, tag + b) for a, b, _ in E], scores={frozenset((tag + a, tag + b)): s for a, b, s in E})
    held = json.load(open(os.path.join(D, "networks.json")))
    r = compare_complexes(model(net["1IW7-assembly1.cif"], "1IW7:"), model(held["4IGC.cif"], "4IGC:", ["A", "B", "C", "D", "E", "X"]))
    assert abs(r["relative_distance"] - rd["1IW7|4IGC"]) < 1e-9
