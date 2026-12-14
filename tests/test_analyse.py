"""pcjigsaw-analyse: numbers of the manuscript, agreement with the flow classes, perturbations, command line."""
import json, math, os, random
import pytest
from pcjigsaw import Assembly, ExactSeedFlow, ExactMergerFlow, Perturbation, analyse_perturbation
from pcjigsaw.analyse import Model, read_model, analyse, main

HERE = os.path.dirname(os.path.abspath(__file__)); EX = os.path.join(HERE, "..", "examples", "analyse")
SNARE_DEPS = [("VAMP2", "Complexin"), ("Syntaxin-1A", "Complexin"), ("SNAP25", "Syt-1"), ("Syntaxin-1A", "Syt-1"), ("Syntaxin-1A", "Munc18-1")]


def test_eif3_numbers_of_the_manuscript():
    m = read_model(os.path.join(EX, "eif3_interactions.csv"), dependencies=[("Tif34", "Tif35")])
    r = analyse(m, "Prt1", [["Tif34", "Tif35"], ["Prt1", "Tif34"]])
    assert r["nucleated"]["allowed_binding_orders"] == 6 and r["nucleated"]["conceivable_binding_orders"] == 24
    assert r["modular"]["assembly_trees"] == 14 and r["summary"]["independent_loops"] == 0
    dimer, pt = r["intermediates"]
    assert dimer["nucleated"]["orders_through_it"] == 0 and "nucleus" in dimer["nucleated"]["excluded_because"]
    assert dimer["modular"]["trees_containing_it"] == 5 and abs(dimer["modular"]["support"] - 5 / 14) < 1e-12
    assert pt["nucleated"]["orders_through_it"] == 3


def test_snare_numbers_of_the_manuscript():
    f = os.path.join(EX, "vamp2_interactions.csv")
    r = analyse(read_model(f, dependencies=SNARE_DEPS), "VAMP2", [["SNAP25", "Syntaxin-1A"]])
    assert r["nucleated"]["allowed_binding_orders"] == 756 and r["modular"]["assembly_trees"] == 1242
    assert r["intermediates"][0]["modular"]["trees_containing_it"] == 284 and r["intermediates"][0]["nucleated"]["orders_through_it"] == 0
    seating = read_model(f, dependencies=SNARE_DEPS + [("SNAP25", "Syntaxin-1A")])
    r = analyse(seating, "VAMP2", [["VAMP2", "SNAP25", "Syntaxin-1A"]])
    assert r["nucleated"]["allowed_binding_orders"] == 252 and r["modular"]["assembly_trees"] == 536
    assert r["intermediates"][0]["nucleated"]["orders_through_it"] == 120
    p = analyse(seating, "VAMP2", unavailable=["Syntaxin-1A"])["perturbation"]
    assert p["largest_complex_from_nucleus"] == ["VAMP2", "SNAP25", "Synaptophysin", "SNCA"]
    assert p["blocked_by_dependencies"] == ["Complexin", "Munc18-1", "Syt-1"]


def test_7arc_exact_count_and_log_Z():
    f = os.path.join(HERE, "..", "research", "results", "7arc_contacts_annotated.csv")
    r = analyse(read_model(f, columns=("chain_a", "chain_b"), score_column="atom_pairs"))
    assert r["summary"] == dict(subunits=16, interfaces=46, independent_loops=31, binding_dependencies=0, competitions=0)
    assert r["modular"]["assembly_trees"] == 12053980388669 and r["modular"]["allowed_subcomplexes"] == 30846
    assert abs(r["modular"]["log_Z_with_scores"] - 30.9458) < 1e-4


def test_agrees_with_the_flow_classes_on_random_models():
    rng = random.Random(7)
    for _ in range(60):
        n = rng.randint(3, 7); names = [f"u{i}" for i in range(n)]
        edges = {tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))}
        order = names[:]; rng.shuffle(order)
        deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.15]
        nucleus = order[0]
        comp = [tuple(rng.sample([x for x in names if x != nucleus], 2))] if n > 3 and rng.random() < 0.2 else []
        a = Assembly(contacts=sorted(edges), prerequisites=deps, excludes=[({x}, {y}) for x, y in comp], seed=nucleus, units=names)
        ev = rng.sample(names, rng.randint(2, n - 1))
        r = analyse(Model(names, sorted(edges), deps, comp), nucleus, [ev])
        mf = ExactMergerFlow(a)
        assert r["nucleated"]["allowed_binding_orders"] == round(ExactSeedFlow(a).flow(frozenset()))
        assert r["modular"]["assembly_trees"] == round(mf.flow())
        assert r["intermediates"][0]["modular"]["trees_containing_it"] == round(mf.support(ev)["flow_containing"])
        k = r["intermediates"][0]
        if k["modular"]["trees_containing_it"] == 0: assert k["modular"]["excluded_because"]


def test_scores_cannot_rank_trees_without_a_loop_and_can_with_one():
    tree = Model(list("ABCD"), [("A", "B"), ("B", "C"), ("C", "D")], scores={frozenset("AB"): 900, frozenset("BC"): 30, frozenset("CD"): 200})
    r = analyse(tree); assert abs(r["modular"]["effective_number_of_trees_with_scores"] - r["modular"]["assembly_trees"]) < 1e-9
    ring = Model(list("ABC"), [("A", "B"), ("B", "C"), ("A", "C")], scores={frozenset("AB"): 900, frozenset("BC"): 30, frozenset("AC"): 200})
    r = analyse(ring); assert r["modular"]["effective_number_of_trees_with_scores"] < r["modular"]["assembly_trees"] - 1e-6


def test_abundance_changes_probabilities_not_the_allowed_orders():
    m = Model(list("NABC"), [("N", "A"), ("N", "B"), ("N", "C")], abundance=dict(N=1, A=10, B=1, C=1))
    r = analyse(m, "N", [["N", "A"]])
    assert r["nucleated"]["allowed_binding_orders"] == 6 and r["nucleated"]["effective_number_of_orders_with_abundance"] < 6
    assert abs(r["intermediates"][0]["nucleated"]["support_with_abundance"] - 10 / 12) < 1e-12


def test_competition_and_disconnected_models_are_explained():
    r = analyse(Model(list("ABC"), [("A", "B"), ("A", "C")], competitions=[("B", "C")]), "A", [["A", "B"]])
    assert r["modular"]["assembly_trees"] == 0 and "compete" in r["summary"]["complete_complex"]
    r = analyse(Model(list("ABCD"), [("A", "B"), ("C", "D")]), "A")
    assert r["nucleated"]["allowed_binding_orders"] == 0 and "no interface connects" in r["summary"]["complete_complex"]


def test_variant_report_blocks_the_dependants_of_an_unavailable_component():
    from scijigsaw.cases import ALL_CASES
    r = analyse_perturbation(ALL_CASES["vamp2"], Perturbation("x", unavailable_components=("Syntaxin-1A",)))
    assert r.full_target_reachable is False and r.perturbed_orders == 0
    assert set(r.largest_reachable_state) == {"VAMP2", "SNAP25", "Synaptophysin", "SNCA"}
    assert {u for _, u, _ in r.first_blocked_transitions} == {"Complexin", "Munc18-1", "Syt-1"}
    r = analyse_perturbation(ALL_CASES["vamp2"], Perturbation("y", lost_contacts=(("VAMP2", "Complexin"),)))
    assert r.full_target_reachable and r.perturbed_orders == 252


def test_command_line(capsys):
    f = os.path.join(EX, "eif3_interactions.csv")
    assert main([f, "--nucleus", "Prt1", "--dependency", "Tif34>Tif35", "--intermediate", "Tif34+Tif35", "--remove-each-interface"]) == 0
    out = capsys.readouterr().out
    assert "6 of 24" in out and "14 assembly trees" in out and "on 5 of 14" in out and "excluded because" in out
    assert main([f, "--nucleus", "Nobody"]) == 2


def _write_pdb(path, chains):
    """Toy structure: each chain is a straight line of CA atoms 3.8 A apart, starting at the given point and direction."""
    k = 1; lines = []
    for cid, (x0, y0, z0), (dx, dy, dz) in chains:
        for r in range(1, 26):
            x, y, z = x0 + dx * 3.8 * r, y0 + dy * 3.8 * r, z0 + dz * 3.8 * r
            lines.append("ATOM  %5d  CA  ALA %s%4d    %8.3f%8.3f%8.3f  1.00 20.00           C" % (k, cid, r, x, y, z)); k += 1
    open(path, "w").write("\n".join(lines) + "\nEND\n")


def test_contacts_from_a_structure_feed_the_analysis(tmp_path, capsys):
    from pcjigsaw.contacts import chain_interfaces, main as contacts_main
    pdb = tmp_path / "toy.pdb"
    # A and B run side by side 4 A apart; C runs 4 A from B on the other side; D is far away
    _write_pdb(str(pdb), [("A", (0, 0, 0), (1, 0, 0)), ("B", (0, 4, 0), (1, 0, 0)), ("C", (0, 8, 0), (1, 0, 0)), ("D", (0, 80, 0), (1, 0, 0))])
    chains, rows = chain_interfaces(str(pdb))
    assert list(chains) == ["A", "B", "C", "D"] and [(r["chain_a"], r["chain_b"]) for r in rows] == [("A", "B"), ("B", "C")]
    assert all(r["residues_a"] == 25 and r["residues_b"] == 25 and r["atom_pairs"] == 25 for r in rows)
    out = tmp_path / "i.csv"
    assert contacts_main([str(pdb), "--out", str(out)]) == 0 and "chains without an interface: D" in capsys.readouterr().out
    r = analyse(read_model(str(out), score_column="atom_pairs"), "B")
    assert r["nucleated"]["allowed_binding_orders"] == 2 and r["modular"]["assembly_trees"] == 2


def _all_trees(model):
    """Every assembly tree of a small model with the set of subcomplexes it passes through and its weight (brute force)."""
    from pcjigsaw.analyse import _Engine
    eng = _Engine(model); md = eng.modular(); valid, EC, EW = md["valid"], md["EC"], md["EW"]
    def trees(m):
        if m & (m - 1) == 0: return [(frozenset(), 1.0)]
        out = []; anchor = m & -m; rest = m ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = m ^ a
            if b and valid[a] and valid[b] and EC[m] - EC[a] - EC[b]:
                c = EC[m] - EC[a] - EC[b]; w = math.exp((EW[m] - EW[a] - EW[b]) / c * math.log1p(c)) if md["weighted"] else 1.0
                for ca, wa in trees(a):
                    for cb, wb in trees(b): out.append((ca | cb | {m}, w * wa * wb))
            if sub == 0: break
            sub = (sub - 1) & rest
        return out
    return eng, (trees(eng.full) if valid[eng.full] else [])


def test_modules_as_units_agree_with_brute_force():
    rng = random.Random(11); checked = 0
    for _ in range(160):
        n = rng.randint(5, 7); names = [f"u{i}" for i in range(n)]
        edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n, 2 * n))})
        scores = {frozenset(e): rng.choice([10, 50, 200, 900]) for e in edges}
        order = names[:]; rng.shuffle(order); deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.08]
        model = Model(names, edges, deps, scores=scores)
        pool = names[:]; rng.shuffle(pool); m1 = pool[:rng.randint(2, 3)]; m2 = pool[3:3 + rng.randint(2, 3)] if rng.random() < 0.6 else None
        mods = [m1] + ([m2] if m2 and len(m2) >= 2 else [])
        eng, trees = _all_trees(model); masks = [eng.mask(x) for x in mods]
        good = [(c, w) for c, w in trees if all(k in c for k in masks)]
        r = analyse(model, modules=mods)["modules"]
        assert r["trees_with_every_module_built_as_a_block"] == len(good)
        if good:
            checked += 1
            assert abs(r["log_Z_with_scores"] - math.log(sum(w for _, w in good))) < 1e-9
            assert abs(sum(x["share_of_trees"] for x in analyse(model, modules=mods)["modules"]["last_join"]) - 1) < 1e-9 or len(r["last_join"]) == 8
    assert checked > 20


def test_modules_on_7arc_equal_the_exact_support_and_allow_larger_complexes():
    f = os.path.join(HERE, "..", "research", "results", "7arc_contacts_annotated.csv")
    m = read_model(f, columns=("chain_a", "chain_b"), score_column="atom_pairs"); core = ["E", "F", "G", "S"]      # 24 kDa, 51 kDa, 75 kDa, B8
    r = analyse(m, intermediates=[core], modules=[core])
    assert r["modules"]["trees_with_every_module_built_as_a_block"] == r["intermediates"][0]["modular"]["trees_containing_it"] == 63985656864
    assert abs(r["modules"]["probability_with_scores"] - r["intermediates"][0]["modular"]["support_with_scores"]) < 1e-9
    # 30 subunits in a ring are beyond the limit; as ten modules of three they are not
    names = [f"p{i}" for i in range(30)]; ring = Model(names, [(names[i], names[(i + 1) % 30]) for i in range(30)])
    r = analyse(ring, modules=[names[i:i + 3] for i in range(0, 30, 3)])
    assert "beyond the limit" in r["modular"]["note"] and r["modules"]["units"] == 10 and r["modules"]["trees_with_every_module_built_as_a_block"] > 0


def test_bottlenecks_agree_with_brute_force():
    rng = random.Random(5); checked = 0
    for _ in range(120):
        n = rng.randint(4, 7); names = [f"u{i}" for i in range(n)]
        edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))})
        scores = {frozenset(e): rng.choice([10, 50, 200, 900]) for e in edges} if rng.random() < 0.7 else {}
        order = names[:]; rng.shuffle(order); deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.06]
        model = Model(names, edges, deps, scores=scores); eng, trees = _all_trees(model)
        b = analyse(model, bottlenecks=True)["bottlenecks"]
        if not trees:
            assert "best_supported_by_size" not in b; continue
        checked += 1; tot = len(trees); z = sum(w for _, w in trees); cnt = {}; wt = {}; last = {}
        for c, w in trees:
            for m in c:
                if m & (m - 1) and m != eng.full: cnt[m] = cnt.get(m, 0) + 1; wt[m] = wt.get(m, 0.0) + w
        for row in b["best_supported_by_size"]:
            m = eng.mask(row["subunits"]); k = row["size"]; same = [x for x in cnt if bin(x).count("1") == k]
            assert abs(row["support"] - cnt[m] / tot) < 1e-9
            if scores:
                assert abs(row["support_with_scores"] - wt[m] / z) < 1e-9 and abs(wt[m] - max(wt[x] for x in same)) < 1e-9 * z
            else:
                assert cnt[m] == max(cnt[x] for x in same)
        assert {r["size"] for r in b["best_supported_by_size"]} == {bin(x).count("1") for x in cnt}
        lj = b["last_join"]; single = sum((w if scores else 1) for c, w in trees if any(m & (m - 1) and bin(m).count("1") == n - 1 for m in c))
        assert abs(lj["adds_one_subunit"] - single / (z if scores else tot)) < 1e-9
        # an interface is indispensable exactly when no tree is left without it
        need = {tuple(e) for e in b["indispensable_interfaces"]}
        for e in edges:
            left = _all_trees(Model(names, [x for x in edges if x != e], deps, scores={k: v for k, v in scores.items() if k != frozenset(e)}))[1]
            assert (not left) == (e in need)
    assert checked > 60


def test_bottlenecks_on_7arc_and_command_line(capsys):
    f = os.path.join(HERE, "..", "research", "results", "7arc_contacts_annotated.csv")
    r = analyse(read_model(f, columns=("chain_a", "chain_b"), score_column="atom_pairs"), bottlenecks=True)["bottlenecks"]
    assert len(r["indispensable_interfaces"]) == 2 and len(r["connecting_subunits"]) == 2 and r["obligatory_intermediates"] == []
    assert abs(r["last_join"]["adds_one_subunit"] - 0.8298) < 5e-4 and abs(r["most_shared_intermediate"]["support_with_scores"] - 0.1371) < 5e-4
    assert main([os.path.join(EX, "eif3_interactions.csv"), "--bottlenecks"]) == 0
    out = capsys.readouterr().out
    assert "Bottlenecks of the accepted model" in out and "Tif34 - Tif35" in out and "3 last join" in out


def test_sensitivity_bounds_contain_every_score_in_the_range():
    from pcjigsaw.analyse import sensitivity, _Engine
    f = os.path.join(EX, "eif3_af3_interactions.csv")
    model = read_model(f, score_column="interface_residues", dependencies=[("Tif34", "Tif35")])
    comp = [("Prt1", "Tif35"), ("Prt1", "Nip1"), ("Tif32", "Tif35")]; inter = [["Tif34", "Tif35"], ["Prt1", "Tif34"]]
    v = sensitivity(model, comp, inter, steps=3); g = v["grid"]; assert g == [0.0, 0.5, 1.0] and len(v["computational_interfaces"]) == 3
    a, b = v["intermediates"]; assert abs(a["support_with_scores"] - 0.432) < 1e-3 and abs(b["support_with_scores"] - 0.298) < 1e-3
    assert a["lower"][0][0] == a["upper"][0][0] == a["support_with_scores"]
    for r in (a, b):                       # a wider range can only widen the bounds
        for i in range(3):
            for j in range(3):
                assert r["lower"][i][j] <= r["support_with_scores"] <= r["upper"][i][j]
                if i: assert r["lower"][i][j] <= r["lower"][i - 1][j] + 1e-12 and r["upper"][i][j] >= r["upper"][i - 1][j] - 1e-12
                if j: assert r["lower"][i][j] <= r["lower"][i][j - 1] + 1e-12 and r["upper"][i][j] >= r["upper"][i][j - 1] - 1e-12
    rng = random.Random(3); cs = {frozenset(e) for e in comp}
    for _ in range(300):                   # no score inside the range leaves the bounds
        i, j = rng.randrange(3), rng.randrange(3)
        sc = {e: s * (1 + (g[j] if e in cs else g[i]) * rng.uniform(-1, 1)) for e, s in model.scores.items()}
        eng = _Engine(Model(model.names, model.interfaces, model.dependencies, scores=sc))
        s1, s2 = (eng.modular_support(eng.mask(x))[1] for x in inter)
        assert a["lower"][i][j] - 1e-9 <= s1 <= a["upper"][i][j] + 1e-9 and b["lower"][i][j] - 1e-9 <= s2 <= b["upper"][i][j] + 1e-9
        assert s1 - s2 >= v["comparison"]["lower_bound_of_difference"][i][j] - 1e-9
    assert v["comparison"]["better"] == ["Tif34", "Tif35"] and [h["largest_gamma"] for h in v["comparison"]["holds_up_to"]] == [0.5, 0.5, 0.5]


def test_sensitivity_command_line(capsys):
    args = [os.path.join(EX, "eif3_af3_interactions.csv"), "--score-column", "interface_residues", "--dependency", "Tif34>Tif35",
            "--intermediate", "Tif34+Tif35", "--intermediate", "Prt1+Tif34", "--sensitivity", "--evidence-column", "evidence", "--sensitivity-steps", "2"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Sensitivity to the interface scores" in out and "computational-only: Nip1 - Prt1; Prt1 - Tif35; Tif32 - Tif35" in out
    assert "[Tif34 + Tif35] is better supported than [Prt1 + Tif34]" in out


def _three_descriptor_table(tmp_path):
    import csv as _csv
    rows = list(_csv.DictReader(open(os.path.join(EX, "eif3_af3_interactions.csv"))))
    out = []
    for i, r in enumerate(rows):
        v = float(r["interface_residues"])
        out.append({"protein_a": r["protein_a"], "protein_b": r["protein_b"],
                    "interface_residues": int(v), "atom_pairs": int(v * 7 + (i * 13) % 61 - 30),
                    "apolar_fraction": round(0.30 + 0.04 * (i % 9), 3)})
    p = tmp_path / "three.csv"
    with open(p, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return str(p)


def test_descriptor_shapley_adds_up_to_what_the_descriptors_gain(tmp_path):
    from pcjigsaw.analyse import descriptor_shapley
    import csv as _csv
    path = _three_descriptor_table(tmp_path)
    m = read_model(path)
    cols = {}
    for row in _csv.DictReader(open(path)):
        k = frozenset((row["protein_a"], row["protein_b"]))
        for c in ("interface_residues", "atom_pairs", "apolar_fraction"):
            cols.setdefault(c, {})[k] = float(row[c])
    r = descriptor_shapley(m, cols, [["Prt1", "Tif34", "Tif35"]])
    assert r["models_evaluated"] == 8 and r["adds_up"]
    assert abs(sum(x["shapley"] for x in r["descriptors"]) - r["gain_of_all_descriptors"]) < 1e-3
    assert [x["descriptor"] for x in r["descriptors"]] == sorted(
        (x["descriptor"] for x in r["descriptors"]), key=lambda n: -dict(
            (y["descriptor"], y["shapley"]) for y in r["descriptors"])[n])


def test_descriptor_shapley_needs_columns_and_observed(tmp_path):
    from pcjigsaw.analyse import descriptor_shapley
    m = read_model(os.path.join(EX, "eif3_af3_interactions.csv"))
    assert "note" in descriptor_shapley(m, {}, [["Prt1", "Tif34"]])
    assert "note" in descriptor_shapley(m, {"a": {}}, [])


def test_descriptor_shapley_is_printed_when_asked(tmp_path, capsys):
    path = _three_descriptor_table(tmp_path)
    assert main([path, "--observed", "Prt1+Tif34+Tif35", "--descriptor-column", "interface_residues",
                 "--descriptor-column", "apolar_fraction"]) == 0
    text = capsys.readouterr().out
    assert "over all 4 subsets of the 2 columns" in text
    assert "The values add up to the gain." in text


def test_evidence_shapley_adds_up_to_the_support():
    from pcjigsaw.analyse import evidence_shapley
    m = read_model(os.path.join(EX, "eif3_af3_interactions.csv"))
    r = evidence_shapley(m, [["Prt1", "Tif34", "Tif35"]])
    assert r["models_evaluated"] == 2 ** r["interfaces"] == 128
    one = r["subcomplexes"][0]
    assert one["adds_up"] and abs(one["sum_of_values"] - one["support"]) < 1e-9
    top = one["interfaces"][0]["interface"]
    assert sorted(top) == ["Tif34", "Tif35"]            # an interface of the subcomplex itself leads
    assert any(x["shapley"] < 0 for x in one["interfaces"])   # and one that routes around it is negative


def test_evidence_shapley_of_a_triangle_is_shared_equally():
    from pcjigsaw.analyse import Model, evidence_shapley
    m = Model(names=["A", "B", "C"], interfaces=[("A", "B"), ("B", "C"), ("A", "C")])
    r = evidence_shapley(m, [["A", "B"]])
    v = [x["shapley"] for x in r["subcomplexes"][0]["interfaces"]]
    assert v[0] > v[1] and abs(v[1] - v[2]) < 1e-6      # the pair's own interface leads; the other two tie
    assert abs(sum(v) - r["subcomplexes"][0]["support"]) < 1e-5   # the printed values are rounded


def test_evidence_shapley_refuses_too_many_interfaces():
    from pcjigsaw.analyse import evidence_shapley
    m = read_model(os.path.join(EX, "eif3_af3_interactions.csv"))
    assert "note" in evidence_shapley(m, [["Prt1", "Tif34"]], limit=3)
    assert "note" in evidence_shapley(m, [])            # nothing named


def test_evidence_shapley_is_printed_when_asked(capsys):
    args = [os.path.join(EX, "eif3_af3_interactions.csv"), "--intermediate", "Prt1+Tif34+Tif35",
            "--evidence-shapley"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "divided between the 7 interfaces over all 128 subsets" in text
    assert "The values add up to the support." in text


def test_reliability_ranks_the_periphery_as_least_sound():
    from pcjigsaw.analyse import Model, reliability
    # a path: the two ends are peripheral, the middle subunit holds it together
    names = ["A", "B", "C", "D", "E"]
    m = Model(names=names, interfaces=[("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")])
    r = reliability(m)
    assert [x["rank"] for x in r["subunits"]] == [1, 2, 3, 4, 5]
    assert sorted(r["least_reliable"][:2]) == ["A", "E"]
    assert r["most_reliable"][0] == "C"
    assert 0 < r["algebraic_connectivity"] < 1


def test_reliability_agrees_with_the_eif3_network():
    from pcjigsaw.analyse import reliability
    r = reliability(read_model(os.path.join(EX, "eif3_af3_interactions.csv")))
    by = {x["subunit"]: x for x in r["subunits"]}
    assert by["Prt1"]["interfaces"] == 4 and by["Prt1"]["rank"] == len(r["subunits"])
    assert sorted(r["least_reliable"][:2]) == ["Nip1", "Tif34"]
    assert sorted(x["rank"] for x in r["subunits"]) == list(range(1, len(r["subunits"]) + 1))


def test_reliability_needs_three_subunits():
    from pcjigsaw.analyse import Model, reliability
    assert "note" in reliability(Model(names=["A", "B"], interfaces=[("A", "B")]))


def test_reliability_is_printed_when_asked(capsys):
    args = [os.path.join(EX, "eif3_af3_interactions.csv"), "--score-column", "interface_residues",
            "--reliability"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Reliability of an approximate answer around each subunit" in text
    assert "it does not say whether the accepted model is right" in text


def test_a_computational_interface_without_a_plus_is_reported(capsys):
    args = [os.path.join(EX, "eif3_af3_interactions.csv"), "--score-column", "interface_residues",
            "--intermediate", "Tif34+Tif35", "--sensitivity", "--computational", "Prt1", "--sensitivity-steps", "2"]
    assert main(args) == 2
    assert "must be given as A+B: 'Prt1'" in capsys.readouterr().err


def test_fast_supports_equal_the_engine_and_guided_search_agrees_with_all_corners():
    from pcjigsaw.analyse import sensitivity, _Engine, _FastSupport
    rng = random.Random(11); seen = 0; equal = 0; total = 0
    for trial in range(160):
        n = rng.randint(4, 7); names = [f"u{i}" for i in range(n)]
        edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))})
        scores = {frozenset(e): rng.choice([10, 50, 200, 900]) for e in edges}
        order = names[:]; rng.shuffle(order); deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.05]
        comps = [tuple(rng.sample(names, 2))] if rng.random() < 0.2 else []
        model = Model(names, edges, deps, comps, scores); eng = _Engine(model); md = eng.modular()
        if not md["F"].get(eng.full): continue
        subs = [m for m in md["order"] if m & (m - 1) and m != eng.full and md["F"].get(m)]
        if len(subs) < 2: continue
        hs = rng.sample(subs, 2); fast = _FastSupport(eng, hs); w = [eng.w[(eng.idx[a], eng.idx[b])] for a, b in model.interfaces]
        for h, s in zip(hs, fast.supports(w)): assert abs(s - eng.modular_support(h)[1]) < 1e-9
        seen += 1
        if trial % 4 or len(edges) > 9: continue
        inter = [eng.names(h) for h in hs]; comp = [e for e in edges if rng.random() < 0.4]
        a = sensitivity(model, comp, inter, steps=2, search="corners"); b = sensitivity(model, comp, inter, steps=2, search="guided")
        for ra, rb in zip(a["intermediates"], b["intermediates"]):
            for key, sgn in (("lower", 1), ("upper", -1)):
                for i in range(2):
                    for j in range(2):
                        assert abs(rb[key][i][j] - ra[key][i][j]) < 0.02                  # the two searches find nearly the same extremes
                        total += 1; equal += abs(rb[key][i][j] - ra[key][i][j]) < 1e-3
    assert seen > 50 and total > 40 and equal >= 0.95 * total


# ----------------------------------------------------------------------------- assembly score (version 5.1)
def _percentile_score_by_listing(model, observed):
    """The assembly score from an explicit list of every assembly tree (small models only)."""
    from pcjigsaw.analyse import _Engine
    eng = _Engine(model); md = eng.modular(); valid = md["valid"]; EC = md["EC"]

    def trees(m):
        if m & (m - 1) == 0: return [frozenset()]
        out = []; anchor = m & -m; rest = m ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = m ^ a
            if b and valid[a] and valid[b] and EC[m] - EC[a] - EC[b]:
                for ta in trees(a):
                    for tb in trees(b): out.append(ta | tb | {m})
            if sub == 0: break
            sub = (sub - 1) & rest
        return out
    T = trees(eng.full)
    if not T: return 0.0
    cnt = {}
    for t in T:
        for m in t:
            if m != eng.full: cnt[m] = cnt.get(m, 0) + 1
    tot = 0.0
    for o in observed:
        ev = eng.mask(o); c = cnt.get(ev, 0)
        if c: same = [v for m, v in cnt.items() if bin(m).count("1") == len(o)]; tot += sum(1 for v in same if v <= c) / len(same)
    return tot / len(observed)


def test_assembly_score_equals_explicit_listing_on_random_models():
    from pcjigsaw.analyse import assembly_score
    rng = random.Random(5); seen = 0; zero = 0
    for trial in range(150):
        n = rng.randint(4, 6); names = [f"u{i}" for i in range(n)]
        edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))})
        order = names[:]; rng.shuffle(order); deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.06]
        model = Model(names, edges, deps, [], {}, {})
        obs = [rng.sample(names, rng.randint(2, n - 1)) for _ in range(3)]
        s = assembly_score(model, obs); ref = _percentile_score_by_listing(model, obs)
        assert abs(s["score"] - ref) < 1e-12 and 0.0 <= s["score"] <= 1.0
        assert s["allowed"] == sum(1 for r in s["observed"] if r["support"] > 0)
        for r in s["observed"]:
            assert (r["support"] == 0) == ("excluded_because" in r)
        seen += 1; zero += s["allowed"] == 0
    assert seen == 150 and 0 < zero < 150


def test_assembly_score_eif3_and_ranking_of_candidates(tmp_path, capsys):
    from pcjigsaw.analyse import assembly_score, rank_candidates
    obs = [["Tif34", "Tif35"], ["Prt1", "Tif34"], ["Prt1", "Tif34", "Tif35"]]; dep = [("Tif34", "Tif35")]
    af3 = read_model(os.path.join(EX, "eif3_af3_interactions.csv"), dependencies=dep)
    lit = read_model(os.path.join(EX, "eif3_interactions.csv"), dependencies=dep)
    bad = read_model(os.path.join(EX, "eif3_candidate_misplaced.csv"), dependencies=dep)
    s = assembly_score(af3, obs)
    assert s["assembly_trees"] == 27 and s["allowed"] == 3 and abs(s["score"] - 14 / 15) < 1e-12        # 0.93 in the article
    assert abs(s["observed"][0]["support"] - 12 / 27) < 1e-12 and s["observed"][0]["percentile"] == 1.0
    assert assembly_score(lit, obs)["score"] == 1.0
    b = assembly_score(bad, obs); assert b["allowed"] == 2 and "no interface connects" in b["observed"][0]["excluded_because"]
    rk = rank_candidates({"af3": af3, "literature": lit, "misplaced": bad}, obs)
    assert [r["candidate"] for r in rk] == ["literature", "af3", "misplaced"] and [r["rank"] for r in rk] == [1, 2, 3]
    assert rk[2]["not_allowed"] == ["Tif34 + Tif35"]
    # a model that cannot form scores 0, and a subunit that a candidate lacks counts as not allowed
    apart = Model(["a", "b", "c", "d"], [("a", "b"), ("c", "d")], [], [], {}, {})
    z = assembly_score(apart, [["a", "b"], ["a", "x"]]); assert z["score"] == 0.0 and z["allowed"] == 0
    assert "cannot form" in z["observed"][0]["excluded_because"] and "not in this model" in z["observed"][1]["excluded_because"]
    with pytest.raises(ValueError): assembly_score(af3, [])
    with pytest.raises(ValueError): assembly_score(af3, [["Prt1"]])
    with pytest.raises(ValueError): assembly_score(af3, [list(af3.names)])
    # command line
    args = [os.path.join(EX, "eif3_af3_interactions.csv"), "--dependency", "Tif34>Tif35", "--observed", "Tif34+Tif35", "--observed", "Prt1+Tif34",
            "--observed", "Prt1+Tif34+Tif35", "--candidate", os.path.join(EX, "eif3_interactions.csv"), "--candidate", os.path.join(EX, "eif3_candidate_misplaced.csv")]
    assert main(args) == 0; out = capsys.readouterr().out
    assert "Assembly score against 3 observed subcomplexes: 0.933  (3 of 3 allowed by the model)" in out
    assert "Candidate models ranked by assembly score:" in out and "not allowed: [Tif34 + Tif35]" in out
    assert main(args + ["--json"]) == 0; js = json.loads(capsys.readouterr().out); assert len(js["candidates"]) == 3 and js["assembly_score"]["of"] == 3
    assert main([args[0], "--candidate", args[-1]]) == 2; assert "--candidate needs at least one --observed" in capsys.readouterr().err


def test_assembly_score_with_interface_scores_uses_the_weighted_supports():
    from pcjigsaw.analyse import assembly_score, _Engine
    m = read_model(os.path.join(EX, "eif3_af3_interactions.csv"), score_column="interface_residues", dependencies=[("Tif34", "Tif35")])
    s = assembly_score(m, [["Tif34", "Tif35"], ["Prt1", "Tif34"]]); eng = _Engine(m)
    for r in s["observed"]:
        g, gw = eng.modular_support(eng.mask(r["subunits"])); assert abs(r["support_with_scores"] - gw) < 1e-12 and abs(r["support"] - g / 27) < 1e-12
    allsup = eng.all_supports()
    for mk, (sc, sw) in allsup.items():
        g, gw = eng.modular_support(mk); assert abs(sc - g / 27) < 1e-12 and abs(sw - gw) < 1e-9


def test_assembly_score_of_7arc_and_the_stored_test_of_the_article():
    from pcjigsaw.analyse import assembly_score
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); d = os.path.join(here, "research", "pcj_gfn", "assembly_score")
    mods = [["ND7", "ND9", "PSST", "TYKY", "B13"], ["ND7", "ND9", "PSST", "TYKY"], ["ND7", "ND9"], ["ND7", "ND9", "B13"], ["PSST", "TYKY"],
            ["51 kDa", "24 kDa", "75 kDa", "B8"], ["51 kDa", "24 kDa"], ["51 kDa", "24 kDa", "75 kDa"], ["75 kDa", "B8"], ["B14", "SDAP2"]]
    m = read_model(os.path.join(d, "7arc_contacts_annotated.csv"), columns=("protein_a", "protein_b"))
    s = assembly_score(m, mods); assert s["assembly_trees"] == 12053980388669 and s["allowed"] == 10
    res = [r for p in (0, 1) for r in json.load(open(os.path.join(d, f"decoys_7arc_{p}.json")))]
    nat = next(r for r in res if r["kind"] == "native")
    assert abs(s["score"] - nat["rank_score"]) < 1e-9 and round(s["score"], 2) == 0.80          # the tool and the independent script agree
    for r, v in zip(s["observed"], nat["supports"]): assert abs(r["support"] - v) < 1e-9
    assert len(res) == 354


# ----------------------------------------------------------------------------- symmetry (version 5.3)
def _trees_by_listing(eng):
    md = eng.modular(); valid = md["valid"]; EC = md["EC"]

    def trees(m):
        if m & (m - 1) == 0: return [frozenset()]
        out = []; anchor = m & -m; rest = m ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = m ^ a
            if b and valid[a] and valid[b] and EC[m] - EC[a] - EC[b]:
                for ta in trees(a):
                    for tb in trees(b): out.append(ta | tb | {m})
            if sub == 0: break
            sub = (sub - 1) & rest
        return out
    return trees(eng.full)


def test_symmetry_equals_explicit_listing_on_random_models():
    import itertools
    from pcjigsaw.analyse import symmetry, _Engine, _symmetries, _interface_classes
    rng = random.Random(11); checked = 0; with_sym = 0; with_dep = 0
    for trial in range(260):
        n = rng.randint(3, 6); names = [f"u{i}" for i in range(n)]; kind = rng.choice(["ring", "complete", "random", "path", "star", "two rings"])
        if kind == "ring": edges = [(names[i], names[(i + 1) % n]) for i in range(n)]
        elif kind == "complete": edges = list(itertools.combinations(names, 2))
        elif kind == "path": edges = [(names[i], names[i + 1]) for i in range(n - 1)]
        elif kind == "star": edges = [(names[0], names[i]) for i in range(1, n)]
        elif kind == "two rings":
            n = 6; names = [f"u{i}" for i in range(6)]; edges = [(names[i], names[(i + 1) % 3]) for i in range(3)] + [(names[3 + i], names[3 + (i + 1) % 3]) for i in range(3)] + [(names[i], names[3 + i]) for i in range(3)]
        else: edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))})
        if kind == "two rings": same = [names[:3], names[3:]] if rng.random() < 0.5 else [names]
        elif rng.random() < 0.6: same = [names]
        else:
            k = rng.randint(2, n - 1) if n > 2 else 2; same = [names[:k]] + ([names[k:]] if n - k >= 2 else [])
        deps = [("u0", "u1")] if rng.random() < 0.2 else []
        model = Model(names, edges, deps, [], {}, {}); eng = _Engine(model)
        if not eng.modular()["F"].get(eng.full): continue
        subs = [rng.sample(names, rng.randint(2, n - 1)) for _ in range(2)]
        v = symmetry(model, same, subcomplexes=subs); T = _trees_by_listing(eng); assert len(T) == v["assembly_trees"]
        types = {x: ("u", x) for x in names}
        for k, g in enumerate(same):
            for x in g: types[x] = ("g", k)
        auts, _ = _symmetries(model, types, _interface_classes(model, types)); assert len(auts) == v["symmetries"]
        img = lambda g, m: sum(1 << g[i] for i in range(n) if m >> i & 1)
        for g in auts:                                        # every permutation found is a symmetry of the set of assembly trees
            assert {frozenset(img(g, m) for m in t) for t in T} == set(T)
        seen = set(); orbits = 0
        for t in T:
            if t in seen: continue
            orbits += 1
            for g in auts: seen.add(frozenset(img(g, m) for m in t))
        assert orbits == v["trees_up_to_symmetry"], (kind, n, same, orbits, v["trees_up_to_symmetry"])
        for r in v["classes"]:
            orb = {eng.mask(c) for c in r["copies"]}; ev = eng.mask(r["subunits"])
            assert abs(r["support_any_copy"] - sum(1 for t in T if orb & t) / len(T)) < 1e-12
            assert abs(r["support_one_copy"] - sum(1 for t in T if ev in t) / len(T)) < 1e-12
        checked += 1; with_sym += v["symmetries"] > 1; with_dep += bool(deps)
    assert checked > 200 and with_sym > 120 and with_dep > 20


def test_symmetry_of_haemoglobin_and_of_rings(capsys):
    from pcjigsaw.analyse import symmetry
    f = os.path.join(EX, "haemoglobin_2qsp_interfaces.csv"); same = [["A", "C"], ["B", "D"]]
    m = read_model(f, score_column="atom_pairs"); v = symmetry(m, same)
    assert v["symmetries"] == 2 and v["assembly_trees"] == 15 and v["trees_up_to_symmetry"] == 9 and v["equivalent_subunits"] == [["A", "C"], ["B", "D"]]
    by = {"+".join(r["subunits"]): r for r in v["classes"]}
    assert len(by["A+B"]["copies"]) == 2 and abs(by["A+B"]["support_one_copy"] - 0.2) < 1e-12 and abs(by["A+B"]["support_any_copy"] - 1 / 3) < 1e-12
    assert len(by["A+C"]["copies"]) == 1 and abs(by["A+C"]["support_any_copy"] - 0.2) < 1e-12
    got = {k: round(by[k]["support_any_copy_with_scores"], 2) for k in ("A+B", "A+D", "A+C", "B+D")}
    assert got == {"A+B": 0.40, "A+D": 0.36, "A+C": 0.13, "B+D": 0.14}                                   # the values of the article
    # without scores every alpha-beta interface is of one kind: four symmetries; the declared kinds give two again
    assert symmetry(read_model(f), same)["symmetries"] == 4
    kinds = {frozenset("AB"): "a1b1", frozenset("CD"): "a1b1", frozenset("AD"): "a1b2", frozenset("BC"): "a1b2", frozenset("AC"): "aa", frozenset("BD"): "bb"}
    assert symmetry(read_model(f), same, interface_classes=kinds)["symmetries"] == 2
    # rings of identical subunits: the network of a ring of n has 2n symmetries
    for n, trees, classes in ((3, 3, 1), (4, 10, 2), (6, 126, 12), (7, 462, 34), (8, 1716, 111), (12, 352716, 14728)):
        names = [f"s{i}" for i in range(n)]; v = symmetry(Model(names, [(names[i], names[(i + 1) % n]) for i in range(n)]), [names])
        assert (v["symmetries"], v["assembly_trees"], v["trees_up_to_symmetry"]) == (2 * n, trees, classes)
    # no identical subunits: one symmetry, nothing changes
    v = symmetry(read_model(os.path.join(EX, "eif3_af3_interactions.csv")), []); assert v["symmetries"] == 1 and v["assembly_trees"] == v["trees_up_to_symmetry"]
    with pytest.raises(ValueError): symmetry(m, [["A"]])
    with pytest.raises(ValueError): symmetry(m, [["A", "Z"]])
    with pytest.raises(ValueError): symmetry(m, [["A", "C"], ["C", "B"]])
    args = [f, "--same", "A+C", "--same", "B+D", "--score-column", "atom_pairs", "--intermediate", "A+B+C"]
    assert main(args) == 0; out = capsys.readouterr().out
    assert "Symmetry: 2 symmetries of the model" in out and "assembly trees: 15; up to symmetry: 9  (reduction 1.67-fold)" in out
    assert "[A + B]: 2 copies  (A+B, C+D): one copy 0.200, any copy 0.333; with scores 0.254 and 0.399" in out
    assert main(args[:5] + ["--interface-class-column", "interface_kind", "--json"]) == 0; js = json.loads(capsys.readouterr().out); assert js["symmetry"]["symmetries"] == 2
    assert main([f, "--interface-class-column", "interface_kind"]) == 2; capsys.readouterr()


def test_suggest_same_groups_copies_of_one_protein_and_reports_the_departure_from_symmetry(capsys):
    from pcjigsaw.analyse import suggest_same, symmetry
    hb = read_model(os.path.join(EX, "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs")
    kinds = {"A": "alpha", "C": "alpha", "B": "beta", "D": "beta"}
    v = suggest_same(hb, kinds=kinds)
    assert v["same_argument"] == ["A+C", "B+D"] and all(0 < r["largest_difference_within"] < 0.05 for r in v["groups"])
    # the pattern alone cannot tell alpha from beta: without the proteins all four are one group
    assert suggest_same(hb)["same_argument"] == ["A+B+C+D"] and not suggest_same(hb)["proteins_known"]
    # copies of one protein in different surroundings are not grouped: a chain a-b-c-d where a and c are the same protein
    ch = Model(list("abcd"), [("a", "b"), ("b", "c"), ("c", "d")]); w = suggest_same(ch, kinds={"a": "p", "c": "p", "b": "q", "d": "r"})
    assert w["groups"] == [] and w["copies_in_different_surroundings"][0]["groups"] == [["a"], ["c"]]
    assert suggest_same(ch)["same_argument"] == ["a+d", "b+c"]                       # the two ends and the two middle positions look alike
    s = symmetry(hb, [["A", "C"], ["B", "D"]])["departure_from_symmetry"]
    assert abs(s["largest_relative_difference_of_scores"] - (306 - 268) / 306) < 1e-12 and 0 < s["largest_difference_of_descriptions"] < 0.05
    assert "departure_from_symmetry" not in symmetry(Model(list("abc"), [("a", "b"), ("b", "c"), ("c", "a")]), [["a", "b", "c"]])
    assert main([os.path.join(EX, "haemoglobin_2qsp_interfaces.csv"), "--proteins", os.path.join(EX, "haemoglobin_2qsp_proteins.csv"), "--score-column", "atom_pairs", "--suggest-same"]) == 0
    out = capsys.readouterr().out; assert '--same "A+C" --same "B+D"' in out and "haemoglobin alpha" in out


def test_transport_is_exact_and_the_wl_distance_behaves_as_a_distance(capsys):
    from pcjigsaw.analyse import compare_complexes, wl_distance, _transport
    import itertools
    rng = random.Random(3)
    for _ in range(30):                                # equal masses: the optimum is a permutation, found by listing them all
        n = rng.randint(1, 6); c = [[rng.random() for _ in range(n)] for _ in range(n)]; v, plan = _transport([1 / n] * n, [1 / n] * n, c)
        assert abs(v - min(sum(c[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n))) / n) < 1e-12 and abs(sum(plan.values()) - 1) < 1e-12
    v, plan = _transport([0.5, 0.5], [0.25, 0.75], [[0.0, 1.0], [1.0, 0.0]]); assert abs(v - 0.25) < 1e-12 and abs(plan[(0, 1)] - 0.25) < 1e-12
    af = read_model(os.path.join(EX, "eif3_af3_interactions.csv"), score_column="interface_residues")
    new = {x: f"s{k}" for k, x in enumerate(reversed(af.names))}
    copy = Model(list(new.values()), [(new[a], new[b]) for a, b in af.interfaces], scores={frozenset((new[a], new[b])): af.scores[frozenset((a, b))] for a, b in af.interfaces})
    w = wl_distance(af, copy); assert w["distance"] < 1e-12 and w["enough_levels_to_decide_zero"]          # a renamed copy
    d = []
    for k in (1, 2, 3):                                # fewer interfaces: further away
        keep = af.interfaces[:-k]; d.append(wl_distance(af, Model(list(af.names), keep, scores={frozenset(e): af.scores[frozenset(e)] for e in keep}))["distance"])
    assert 0 < d[0] < d[1] < d[2]
    hb = read_model(os.path.join(EX, "haemoglobin_2qsp_interfaces.csv")); lit = read_model(os.path.join(EX, "eif3_interactions.csv"))
    x, y, z = wl_distance(lit, hb)["distance"], wl_distance(hb, lit)["distance"], wl_distance(hb, af)["distance"]
    assert abs(x - y) < 1e-9 and wl_distance(lit, af)["distance"] <= x + z + 1e-9                      # symmetric; triangle inequality
    w = wl_distance(lit, af, depth=8); assert all(q >= p - 1e-12 for p, q in zip(w["per_level"], w["per_level"][1:]))   # does not decrease with the level
    prism = Model(list("abcdef"), [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "d"), ("a", "d"), ("b", "e"), ("c", "f")])
    k33 = Model(list("abcdef"), [(p, q) for p in "abc" for q in "def"])
    assert wl_distance(prism, k33)["distance"] == 0                                                    # the limit of the refinement (Proposition S8)
    # two models of one complex: compared by name as well
    r = compare_complexes(lit, read_model(os.path.join(EX, "eif3_af3_interactions.csv"))); b = r["by_name"]
    assert b["interfaces_in_both"] == 4 and b["interfaces_only_in_this"] == [] and b["interfaces_only_in_the_other"] == ["Nip1 - Prt1", "Prt1 - Tif35", "Tif32 - Tif35"]
    q = b["intermediates"]; assert (q["possible_in_both"], q["possible_only_here"], q["possible_only_in_the_other"]) == (9, 0, 11)
    top = q["largest_changes_of_support"][0]; assert top["subunits"] == ["Prt1", "Tif32"] and abs(top["support_here"] - 5 / 14) < 1e-9
    assert "by_name" not in compare_complexes(lit, hb) and 0 < compare_complexes(lit, hb)["relative_distance"] < 1
    assert main([os.path.join(EX, "eif3_interactions.csv"), "--compare", os.path.join(EX, "eif3_af3_interactions.csv")]) == 0
    out = capsys.readouterr().out; assert "Weisfeiler-Lehman distance: 1.768; relative: 0.145" in out and "only in the other: Nip1 - Prt1; Prt1 - Tif35; Tif32 - Tif35" in out


# ---- join weight with time (--join-weight time)
from pcjigsaw.analyse import _Engine

def _trees_with_joins(names, edges):
    import itertools
    adj = {n: set() for n in names}
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    def conn(S):
        seen = {min(S)}; todo = list(seen)
        while todo:
            u = todo.pop()
            for v in adj[u] & S - seen: seen.add(v); todo.append(v)
        return seen == S
    def T(S):
        if len(S) == 1: return [S]
        L = sorted(S); out = []
        for k in range(len(L) - 1):
            for sub in itertools.combinations(L[1:], k):
                a = frozenset((L[0],) + sub); b = S - a
                if conn(set(a)) and conn(set(b)) and any(adj[u] & b for u in a):
                    out += [(S, ta, tb) for ta in T(a) for tb in T(b)]
        return out
    return T(frozenset(names))


def _tree_joins(t):
    if isinstance(t, frozenset): return []
    top = lambda x: x if isinstance(x, frozenset) else x[0]
    return _tree_joins(t[1]) + _tree_joins(t[2]) + [(top(t[1]), top(t[2]))]


def test_join_weight_time_agrees_with_enumeration():
    import math
    names = list("ABCDE"); sc = {("A", "B"): 900, ("B", "C"): 150, ("A", "C"): 400, ("C", "D"): 700, ("D", "E"): 60, ("C", "E"): 300, ("A", "E"): 220}
    for jw in ("interfaces", "time"):
        model = Model(names, list(sc), scores={frozenset(e): v for e, v in sc.items()}, join_weight=jw); eng = _Engine(model); md = eng.modular()
        w = {frozenset((names[i], names[j])): v for (i, j), v in eng.w.items()}; z = 0.0
        for t in _trees_with_joins(names, list(sc)):
            lw = 0.0
            for X, Y in _tree_joins(t):
                cr = [v for e, v in w.items() if len(e & X) == 1 and len(e & Y) == 1]
                lw += sum(cr) / (len(X) + len(Y) - 1) if jw == "time" else sum(cr) / len(cr) * math.log1p(len(cr))
            z += math.exp(lw)
        assert abs(md["Z"][eng.full] - z) < 1e-9 * z


def test_join_weight_time_orders_a_network_without_loops():
    # a chain A-B-C has two trees; interface scores alone cannot separate them, the time of the joins can
    sc = {frozenset(("A", "B")): 2000, frozenset(("B", "C")): 200}
    plain = analyse(Model(list("ABC"), [("A", "B"), ("B", "C")], scores=sc), intermediates=[["A", "B"], ["B", "C"]])
    timed = analyse(Model(list("ABC"), [("A", "B"), ("B", "C")], scores=sc, join_weight="time"), intermediates=[["A", "B"], ["B", "C"]])
    key = "support_with_scores"; p = [x["modular"][key] for x in plain["intermediates"]]; q = [x["modular"][key] for x in timed["intermediates"]]
    assert abs(p[0] - p[1]) < 1e-12 and q[0] > q[1] and abs(q[0] + q[1] - 1) < 1e-12


def test_join_weight_time_counts_subunits_in_modules_and_is_checked():
    sc = {("A", "B"): 900, ("B", "C"): 150, ("A", "C"): 400, ("C", "D"): 700}
    model = Model(list("ABCD"), list(sc), scores={frozenset(e): v for e, v in sc.items()}, join_weight="time"); eng = _Engine(model)
    c = eng.coarse([0b0011, 0b0100, 0b1000])
    assert c.jf(0b011, 2) == 1 / 2 and c.jf(0b111, 1) == 1 / 3 and eng.jf(0b0011, 1) == 1.0
    assert model.without_interface("A", "C").join_weight == "time" and model.without_subunits(["D"])[0].join_weight == "time"
    with pytest.raises(ValueError): Model(list("AB"), [("A", "B")], join_weight="order")


def test_join_weight_time_on_the_command_line(tmp_path, capsys):
    f = tmp_path / "i.csv"; f.write_text("protein_a,protein_b,size\nA,B,2000\nB,C,200\n")
    assert main([str(f), "--score-column", "size", "--intermediate", "A+B", "--join-weight", "time", "--json"]) == 0
    out = json.loads(capsys.readouterr().out); assert out["intermediates"][0]["modular"]["support_with_scores"] > 0.7 and "join_weight" in out["modular"]
    assert main([str(f), "--score-column", "size", "--intermediate", "A+B", "--json"]) == 0
    out = json.loads(capsys.readouterr().out); assert abs(out["intermediates"][0]["modular"]["support_with_scores"] - 0.5) < 1e-12 and "join_weight" not in out["modular"]


# ----------------------------------------------------------------------------- size rule
def _sized(rows):
    names = []
    for a, b, _ in rows:
        for x in (a, b):
            if x not in names: names.append(x)
    return Model(names, [(a, b) for a, b, _ in rows], scores={frozenset((a, b)): s for a, b, s in rows})


def test_size_rule_pairwise_and_subcomplex_can_differ():
    from pcjigsaw.analyse import size_rule
    # A-B is the largest interface; C has two middling interfaces with A and B, D one interface with A just above each of them
    m = _sized([("A", "B", 1000), ("A", "D", 500), ("A", "C", 400), ("B", "C", 400)])
    p = size_rule(m, "pairwise"); s = size_rule(m, "subcomplex")
    assert p["unique"] and [set(j["part_1"]) | set(j["part_2"]) for j in p["joins"]] == [{"A", "B"}, {"A", "B", "D"}, {"A", "B", "C", "D"}]
    assert s["unique"] and [set(j["part_1"]) | set(j["part_2"]) for j in s["joins"]] == [{"A", "B"}, {"A", "B", "C"}, {"A", "B", "C", "D"}]
    assert s["joins"][1]["size"] == 800 and p["joins"][1]["size"] == 500
    # the supports are those of the exact analysis
    r = analyse(m, None, [["A", "B"]]); ab = [x for x in s["subcomplexes"] if set(x["subunits"]) == {"A", "B"}][0]
    assert abs(ab["support_with_scores"] - r["intermediates"][0]["modular"]["support_with_scores"]) < 1e-12 and s["assembly_trees"] == r["modular"]["assembly_trees"]


def test_size_rule_follows_every_order_of_equal_sizes():
    from pcjigsaw.analyse import size_rule
    m = _sized([("A", "B", 1000), ("C", "D", 1010), ("A", "C", 300)])          # the two dimers differ by 1%: one tree, whichever comes first
    v = size_rule(m, "subcomplex"); assert v["trees"] == 1 and {frozenset(x["subunits"]) for x in v["subcomplexes"]} == {frozenset("AB"), frozenset("CD")}
    m = _sized([("A", "B", 1000), ("B", "C", 1005), ("C", "A", 990)])          # a ring of three equal interfaces: three trees
    v = size_rule(m, "pairwise"); assert v["trees"] == 3 and not v["unique"] and all(abs(x["share_of_rule_trees"] - 1 / 3) < 1e-12 for x in v["subcomplexes"])
    assert size_rule(m, "pairwise", tolerance=0.0)["trees"] == 1


def test_size_rule_is_checked():
    from pcjigsaw.analyse import size_rule
    with pytest.raises(ValueError, match="size of every interface"): size_rule(Model(["A", "B", "C"], [("A", "B"), ("B", "C")], scores={frozenset("AB"): 5.0}))
    with pytest.raises(ValueError, match="one of"): size_rule(_sized([("A", "B", 1.0)]), "largest")
    with pytest.raises(ValueError, match="connected"): size_rule(_sized([("A", "B", 1.0), ("C", "D", 1.0)]))
    m = _sized([("A", "B", 9.0), ("B", "C", 3.0)]); m.dependencies.append(("C", "A"))
    assert "note_rules" in size_rule(m)


def test_size_rule_on_the_command_line(tmp_path, capsys):
    f = tmp_path / "i.csv"; f.write_text("protein_a,protein_b,size\nA,B,2000\nB,C,200\nC,D,900\n")
    assert main([str(f), "--score-column", "size", "--size-rule", "subcomplex"]) == 0
    out = capsys.readouterr().out; assert "Size rule (subcomplex" in out and "step 1: (A) joins (B), size 2000" in out and "step 2: (C) joins (D), size 900" in out
    assert main([str(f), "--score-column", "size", "--size-rule", "pairwise", "--json"]) == 0
    v = json.loads(capsys.readouterr().out)["size_rule"]; assert v["rule"] == "pairwise" and v["unique"] and len(v["joins"]) == 3
    assert main([str(f), "--size-rule", "pairwise"]) == 2 and "--score-column" in capsys.readouterr().err


def test_buried_surface_of_the_interfaces(tmp_path, capsys):
    from pcjigsaw.contacts import chain_interfaces, main as contacts_main
    lines = []; n = 0
    def strand(chain, x0, y0, m=25):
        nonlocal n
        for i in range(m):
            for name, dx in (("N", -1.2), ("CA", 0.0), ("C", 1.2)):
                n += 1; lines.append(f"ATOM  {n:5d}  {name:<3s} ALA {chain}{i + 1:4d}    {x0 + dx + 3.8 * i:8.3f}{y0:8.3f}{0.0:8.3f}  1.00  0.00           {name[0]}")
    strand("A", 0, 0, 40); strand("B", 0, 4.0, 40); strand("C", 0, 8.0, 20)     # B lies between A and C; C is half as long
    pdb = tmp_path / "s.pdb"; pdb.write_text("\n".join(lines) + "\nEND\n")
    chains, rows = chain_interfaces(str(pdb), buried_surface=True); by = {(r["chain_a"], r["chain_b"]): r for r in rows}
    assert set(by) == {("A", "B"), ("B", "C")} and by[("A", "B")]["buried_surface"] > by[("B", "C")]["buried_surface"] > 100
    assert "buried_surface" not in chain_interfaces(str(pdb))[1][0]
    out = tmp_path / "i.csv"; assert contacts_main([str(pdb), "--out", str(out), "--buried-surface"]) == 0; capsys.readouterr()
    assert main([str(out), "--score-column", "buried_surface", "--size-rule", "subcomplex", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)["size_rule"]["joins"]; assert {j[0]["part_1"][0], j[0]["part_2"][0]} == {"A", "B"}


def test_descriptors_and_assembly_score_of_the_interfaces(tmp_path, capsys):
    import csv
    from pcjigsaw.contacts import chain_interfaces, assembly_scores, main as contacts_main, DESCRIPTORS, IMPORTANCE, SIZE_LINE
    lines = []; n = 0
    def strand(chain, y0, m, res):
        nonlocal n
        for i in range(m):
            for name, dx in (("N", -1.2), ("CA", 0.0), ("C", 1.2), ("O", 1.2)):
                n += 1; lines.append(f"ATOM  {n:5d}  {name:<3s} {res} {chain}{i + 1:4d}    {dx + 3.8 * i:8.3f}{y0 + (1.2 if name == 'O' else 0.0):8.3f}{0.0:8.3f}  1.00  0.00           {name[0]}")
    strand("A", 0.0, 40, "LEU"); strand("B", 4.0, 40, "LEU"); strand("C", 8.0, 20, "ASP")          # A-B apolar and long; B-C charged on one side and short
    pdb = tmp_path / "s.pdb"; pdb.write_text("\n".join(lines) + "\nEND\n")
    chains, rows = chain_interfaces(str(pdb), descriptors=True); by = {(r["chain_a"], r["chain_b"]): r for r in rows}
    ab, bc = by[("A", "B")], by[("B", "C")]
    assert ab["apolar_fraction"] == 1.0 and 0 < bc["apolar_fraction"] < 1 and ab["uncharged_fraction"] == 1.0 and bc["uncharged_fraction"] < 1 and ab["hot_spot_fraction"] == 0.0
    assert all(k in ab for k in DESCRIPTORS) and ab["buried_surface"] > bc["buried_surface"] > 0 and ab["hbond_density"] >= 0 and ab["least_compact_chain"] > 1
    assert ab["assembly_score"] > bc["assembly_score"] > 0                      # the larger, apolar interface scores higher
    # the score is the declared combination, and equal interfaces get equal scores
    r2 = assembly_scores([dict(r) for r in rows]); assert [x["assembly_score"] for x in r2] == [x["assembly_score"] for x in rows]
    same = assembly_scores([dict(ab), dict(ab)]); assert same[0]["assembly_score"] == same[1]["assembly_score"] == 1.0
    assert IMPORTANCE["size"] > 0 > IMPORTANCE["least_compact_chain"] and set(SIZE_LINE) == set(DESCRIPTORS)
    assert "assembly_score" not in chain_interfaces(str(pdb), buried_surface=True)[1][0]
    out = tmp_path / "i.csv"; assert contacts_main([str(pdb), "--out", str(out), "--descriptors"]) == 0; capsys.readouterr()
    head = next(csv.reader(open(out))); assert head[-2:] == ["assembly_score", "atom_pairs_12"] and "buried_surface" in head and all(k in head for k in DESCRIPTORS)
    assert ab["atom_pairs_12"] > bc["atom_pairs_12"] > bc["atom_pairs"] > 0 and isinstance(ab["atom_pairs_12"], int)      # more pairs within 12 A than within 5 A
    assert main([str(out), "--score-column", "atom_pairs_12", "--size-rule", "pairwise", "--json"]) == 0
    assert {x[0] for x in (lambda j: (j[0]["part_1"], j[0]["part_2"]))(json.loads(capsys.readouterr().out)["size_rule"]["joins"])} == {"A", "B"}
    assert main([str(out), "--score-column", "assembly_score", "--size-rule", "pairwise", "--join-weight", "time", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)["size_rule"]["joins"]; assert {j[0]["part_1"][0], j[0]["part_2"][0]} == {"A", "B"}
