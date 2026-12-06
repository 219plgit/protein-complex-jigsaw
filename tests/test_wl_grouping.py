"""Weisfeiler-Lehman labels for sampled pathways and their intermediates (research/pcj_gfn/symmetry_gfn/wl_grouping.py)."""
import os, sys, math
import pytest
torch = pytest.importorskip("torch"); pytest.importorskip("networkx")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "research", "pcj_gfn", "symmetry_gfn"))


def _setup(net):
    import wl_grouping as g
    names, types, E, expected = g.network(net); n = len(names); adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for (i, j), (c, w) in E.items(): adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = w
    P = g.Problem(adj, W); EC = {e: c for e, (c, w) in E.items()}; group = g.automorphisms(types, EC); T = g.mask_tables(n, group); L = g.Labels(types, EC)
    return g, P, types, EC, group, T, L, expected


def _trees(P, m):
    if m & (m - 1) == 0: yield (), {}
    else:
        for x, y in zip(P.states[m][0].tolist(), P.states[m][1].tolist()):
            for ta, ka in _trees(P, x):
                for tb, kb in _trees(P, y): yield (m,) + ta + tb, {m: (x, y), **ka, **kb}


@pytest.mark.parametrize("net", ["hb", "ring7", "stack3"])
def test_labels_give_exactly_the_classes_that_the_symmetries_give(net):
    g, P, types, EC, group, T, L, expected = _setup(net); assert len(group) == expected["symmetries"]
    sub = {m: L.subcomplex(m) for m in P.logZ}; many = [m for m in P.logZ if m & (m - 1)]
    orbits = {m: int(T[:, m].min()) for m in many}; pairs = {(sub[m], orbits[m]) for m in many}
    assert len({l for l, o in pairs}) == len({o for l, o in pairs}) == len(pairs)          # one label per class of subcomplexes, and the reverse
    classes = set(); labels = {}; count = 0
    for masks, kids in _trees(P, P.full):
        count += 1; c = min(tuple(sorted(T[k, np.array(masks)].tolist())) for k in range(len(group))); classes.add(c); labels.setdefault(L.tree(P.full, kids, sub), set()).add(c)
    assert count == expected["trees"] and len(classes) == expected["up_to_symmetry"] == len(labels) and all(len(v) == 1 for v in labels.values())


def test_any_copy_support_of_the_haemoglobin_dimers_agrees_with_pcjigsaw_analyse():
    g, P, types, EC, group, T, L, expected = _setup("hb"); sys.path.insert(0, os.path.join(ROOT, "src"))
    from pcjigsaw.analyse import read_model, symmetry
    v = symmetry(read_model(os.path.join(ROOT, "examples", "analyse", "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs"), [["A", "C"], ["B", "D"]])
    order = sorted(P.states, key=lambda m: bin(m).count("1")); Ps = {m: P.states[m][3].astype(np.float64) for m in order}
    for r in v["classes"]:
        copies = [sum(1 << "ABCD".index(x) for x in c) for c in r["copies"]]
        assert abs(1 - g.avoid(P, order, Ps, [copies])[0] - r["support_any_copy_with_scores"]) < 1e-5


def test_prism_and_K33_have_one_description_and_different_numbers_of_assembly_trees():
    """The limit of the Weisfeiler-Lehman description (Supplementary Proposition on PCJ-WLGFN)."""
    import wl_limits as w
    prism = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]; k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
    Pp, Pk = w.problem(6, prism), w.problem(6, k33)
    assert round(math.exp(Pp.logZ[63])) == 393 and round(math.exp(Pk.logZ[63])) == 450
    assert np.abs(w.description(Pp, [63]) - w.description(Pk, [63])).max() < 1e-12
    names, types, E, _ = w.network("stack3"); adj = np.zeros((6, 6), dtype=np.float32)
    for (i, j) in E: adj[i, j] = adj[j, i] = 1
    r = w.gap_within_description(w.Problem(adj, np.zeros((6, 6), dtype=np.float32)))       # on the prism itself, one description never covers two exact values
    assert r["largest_gap_of_exact_logZ_within_a_description"] < 1e-9 and r["distinct_descriptions"] == r["distinct_exact_values"] == 8
