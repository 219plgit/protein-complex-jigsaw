"""Binding dependencies on any of several subunits (``A|C>B``) and competitions among several (``A|B|C``), checked against an
explicit listing of every pathway that shares no code with the calculation."""
import itertools, os, random
import pytest
from pcjigsaw.analyse import Model, analyse, symmetry, main, _dependencies, _competitions, read_model

HERE = os.path.dirname(os.path.abspath(__file__)); EX = os.path.join(HERE, "..", "examples", "analyse")


def _allowed(S, model):
    """Is the set of subunits S an allowed subcomplex? Written from the definition."""
    S = set(S)
    if len(S) == 1: return True
    seen = {next(iter(sorted(S)))}; todo = list(seen)
    while todo:
        x = todo.pop()
        for a, b in model.interfaces:
            for p, q in ((a, b), (b, a)):
                if p == x and q in S and q not in seen: seen.add(q); todo.append(q)
    if seen != S: return False
    if any(b in S and a not in S for a, b in model.dependencies): return False
    if any(b in S and not set(g) & S for g, b in model.any_dependencies): return False
    return not any(a in S and b in S for a, b in model.competitions)


def _trees(S, model, memo):
    """Every assembly tree of S as the set of subcomplexes (of more than one subunit) that it passes through."""
    S = frozenset(S)
    if S in memo: return memo[S]
    if len(S) == 1: memo[S] = [frozenset()]; return memo[S]
    out = []; first = min(S); rest = sorted(S - {first})
    for k in range(len(rest)):
        for extra in itertools.combinations(rest, k):
            A = frozenset((first,) + extra); B = S - A
            if not B or not _allowed(A, model) or not _allowed(B, model): continue
            if not any((a in A and b in B) or (a in B and b in A) for a, b in model.interfaces): continue
            for ta in _trees(A, model, memo):
                for tb in _trees(B, model, memo): out.append(ta | tb | {S})
    memo[S] = out; return out


def _orders(model, nucleus):
    """Every binding order from the nucleus, as the list of growing sets."""
    full = set(model.names); out = []

    def go(S, path):
        if S == full: out.append(path); return
        for u in model.names:
            if u in S: continue
            if not any((a == u and b in S) or (b == u and a in S) for a, b in model.interfaces): continue
            if any(b == u and a not in S for a, b in model.dependencies): continue
            if any(b == u and not set(g) & S for g, b in model.any_dependencies): continue
            if any((a == u and b in S) or (b == u and a in S) for a, b in model.competitions): continue
            go(S | {u}, path + [frozenset(S | {u})])
    go({nucleus}, [frozenset({nucleus})]); return out


def _random_model(rng, n, copies=False):
    names = [f"u{i}" for i in range(n)]
    edges = sorted({tuple(sorted(rng.sample(names, 2))) for _ in range(rng.randint(n - 1, 2 * n))})
    order = names[:]; rng.shuffle(order)
    deps = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.06]
    anyd = []
    for _ in range(rng.randint(1, 2)):
        after = rng.choice(names); group = rng.sample([x for x in names if x != after], rng.randint(2, min(3, n - 1)))
        anyd.append((tuple(group), after))
    comp = [tuple(rng.sample(names, 2))] if n > 3 and rng.random() < 0.15 else []
    return Model(names, edges, deps + anyd, comp)


def test_counts_and_supports_equal_explicit_listing_with_dependencies_on_any_of_several():
    rng = random.Random(5); alive = 0; excluded = 0; nucleated_alive = 0
    for _ in range(400):
        n = rng.randint(3, 7); model = _random_model(rng, n); assert model.any_dependencies
        nucleus = rng.choice(model.names); ev = rng.sample(model.names, rng.randint(2, n - 1))
        r = analyse(model, nucleus, [ev]); T = _trees(model.names, model, {}) if _allowed(model.names, model) else []; O = _orders(model, nucleus)
        assert r["modular"]["assembly_trees"] == len(T) and r["nucleated"]["allowed_binding_orders"] == len(O)
        k = r["intermediates"][0]; S = frozenset(ev)
        assert k["modular"]["trees_containing_it"] == sum(1 for t in T if S in t)
        assert k["nucleated"]["orders_through_it"] == sum(1 for o in O if S in o)
        if T and not _allowed(ev, model): assert k["modular"]["excluded_because"]; excluded += 1
        alive += bool(T); nucleated_alive += bool(O)
    assert alive > 150 and nucleated_alive > 100 and excluded > 40


def test_symmetry_with_a_dependency_on_any_copy_equals_explicit_listing():
    rng = random.Random(9); checked = 0; with_sym = 0
    for _ in range(200):
        kind = rng.choice(["ring", "two rings", "star", "complete"])
        if kind == "ring":
            n = rng.randint(4, 6); names = [f"u{i}" for i in range(n)]; edges = [(names[i], names[(i + 1) % n]) for i in range(n)]; same = [names[:n // 2], names[n // 2:]]
        elif kind == "two rings":
            names = [f"u{i}" for i in range(6)]; edges = [(names[i], names[(i + 1) % 3]) for i in range(3)] + [(names[3 + i], names[3 + (i + 1) % 3]) for i in range(3)] + [(names[i], names[3 + i]) for i in range(3)]
            same = [names[:3], names[3:]]
        elif kind == "star":
            n = rng.randint(4, 6); names = [f"u{i}" for i in range(n)]; edges = [(names[0], names[i]) for i in range(1, n)]; same = [names[1:]]
        else:
            n = rng.randint(4, 5); names = [f"u{i}" for i in range(n)]; edges = list(itertools.combinations(names, 2)); same = [names[:2], names[2:]]
        a, b = (same[0], same[-1]) if rng.random() < 0.5 else (same[-1], same[0])
        if kind == "star": anyd = [(tuple(same[0][:rng.randint(2, len(same[0]) - 1)]), same[0][-1])] if rng.random() < 0.5 else [(tuple(same[0]), names[0])]
        elif rng.random() < 0.6: anyd = [(tuple(a), x) for x in b]            # every copy of one kind needs any copy of the other: keeps the symmetry
        else: anyd = [(tuple(a), b[0])]                                       # only one copy needs it: breaks part of the symmetry
        model = Model(names, edges, anyd); n = len(names)
        if not _allowed(names, model): continue
        T = _trees(names, model, {})
        if not T: continue
        v = symmetry(model, same, subcomplexes=[rng.sample(names, 2)]); assert v["assembly_trees"] == len(T)
        kindof = {x: k for k, g in enumerate(same) for x in g}; E = {frozenset(e) for e in model.interfaces}; A = {(frozenset(g), x) for g, x in model.any_dependencies}
        auts = []
        for p in itertools.permutations(names):                               # the symmetries, by trying every permutation
            g = dict(zip(names, p))
            if any(kindof.get(x, x) != kindof.get(g[x], g[x]) for x in names): continue
            if {frozenset((g[x], g[y])) for x, y in model.interfaces} != E: continue
            if {(frozenset(g[x] for x in grp), g[y]) for grp, y in model.any_dependencies} != A: continue
            auts.append(g)
        assert len(auts) == v["symmetries"], (kind, names, anyd, len(auts), v["symmetries"])
        seen = set(); orbits = 0
        for t in T:
            if t in seen: continue
            orbits += 1
            for g in auts: seen.add(frozenset(frozenset(g[x] for x in s) for s in t))
        assert orbits == v["trees_up_to_symmetry"]
        for r in v["classes"]:
            orb = {frozenset(c) for c in r["copies"]}
            assert abs(r["support_any_copy"] - sum(1 for t in T if orb & t) / len(T)) < 1e-12
        checked += 1; with_sym += len(auts) > 1
    assert checked > 120 and with_sym > 60


def test_modules_with_a_dependency_on_any_of_several_equal_explicit_listing():
    rng = random.Random(21); checked = 0
    for _ in range(800):
        n = rng.randint(5, 7); model = _random_model(rng, n); pool = model.names[:]; rng.shuffle(pool)
        mods = [pool[:rng.randint(2, 3)]] + ([pool[3:5]] if rng.random() < 0.5 else [])
        T = _trees(model.names, model, {}) if _allowed(model.names, model) else []
        good = [t for t in T if all(frozenset(m) in t or len(m) == n for m in mods)]
        r = analyse(model, modules=mods)["modules"]
        assert r["trees_with_every_module_built_as_a_block"] == len(good), (model.interfaces, model.rules(), mods)
        checked += bool(good)
    assert checked > 60


def test_removed_subunits_block_a_dependant_only_when_every_alternative_is_gone():
    m = Model(list("abcd"), [("a", "b"), ("b", "c"), ("c", "d"), ("a", "d"), ("a", "c")], [(("a", "c"), "d")])
    assert m.any_dependencies == [(("a", "c"), "d")] and m.dependencies == [] and m.rules() == [(("a", "c"), "d")]
    kept, blocked = m.without_subunits(["a"]); assert blocked == [] and kept.dependencies == [("c", "d")] and kept.any_dependencies == []
    kept, blocked = m.without_subunits(["a", "c"]); assert blocked == ["d"] and kept.names == ["b"]
    r = analyse(m, "b", [["a", "d"], ["b", "c", "d"], ["d", "b"]])
    assert r["summary"]["binding_dependencies"] == 1
    assert r["intermediates"][0]["modular"]["trees_containing_it"] > 0 and r["intermediates"][1]["modular"]["trees_containing_it"] > 0
    with pytest.raises(ValueError): Model(list("ab"), [("a", "b")], [(("a", "b"), "b")])
    with pytest.raises(ValueError): Model(list("ab"), [("a", "b")], [(("a", "x"), "b")])
    assert Model(list("abc"), [("a", "b")], [(("a",), "b")]).dependencies == [("a", "b")]          # a group of one is an ordinary dependency


def test_reason_and_command_line(capsys, tmp_path):
    assert _dependencies(["A>B", "A|C > D", " X | Y|Z>W"]) == [("A", "B"), (("A", "C"), "D"), (("X", "Y", "Z"), "W")]
    assert _competitions(["A|B", "X|Y|Z"]) == [("A", "B"), ("X", "Y"), ("X", "Z"), ("Y", "Z")]
    with pytest.raises(ValueError): _competitions(["A"])
    # a ring of two alpha and two beta: every beta needs one alpha, whichever
    f = tmp_path / "ring.csv"; f.write_text("protein_a,protein_b\na1,b1\nb1,a2\na2,b2\nb2,a1\nb1,b2\n")
    assert main([str(f), "--dependency", "a1|a2>b1", "--dependency", "a1|a2>b2", "--intermediate", "b1+b2", "--intermediate", "a1+b1", "--same", "a1+a2", "--same", "b1+b2"]) == 0
    out = capsys.readouterr().out
    assert "b1 is present without any of a1, a2, one of which must be bound before it" in out and "2 binding dependencies" in out
    m = read_model(str(f), dependencies=_dependencies(["a1|a2>b1", "a1|a2>b2"]))
    assert symmetry(m, [["a1", "a2"], ["b1", "b2"]])["symmetries"] == 4          # the rule on any copy keeps the four symmetries of the ring
    assert symmetry(read_model(str(f), dependencies=[("a1", "b1"), ("a1", "b2")]), [["a1", "a2"], ["b1", "b2"]])["symmetries"] == 2   # naming one copy loses two
    assert main([str(f), "--competition", "a1|a2|b1"]) == 0 and "3 competitions" in capsys.readouterr().out
