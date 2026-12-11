"""Large complexes whose order of assembly is known: RNA polymerase II and the 20S proteasome.

Known orders, written down before the calculation.
  RNA polymerase II of yeast (1WCM, 12 chains; A = Rpb1 ... L = Rpb12).  Wild and Cramer (2012, Trends Biochem Sci 37:99), after the
      bacterial enzyme: the Rpb3 subassembly (Rpb3, Rpb10, Rpb11, Rpb12) forms first, the Rpb2 subassembly (Rpb2, Rpb9) joins it, the
      Rpb1 subassembly (Rpb1, Rpb5, Rpb6, Rpb8) joins last and gives the core of ten subunits; the stalk Rpb4-Rpb7 binds the core.
      Reported subcomplexes: the three subassemblies, Rpb3 with Rpb2 subassembly, the core, the stalk (6).
  20S proteasome of yeast (1RYP, 28 chains; A-G = alpha1-7, H-N = beta1-7, O-U and V-Z,1,2 = the second half).  Review of Tomko and
      Hochstrasser (2013, Annu Rev Biochem 82:415): the alpha ring forms first; beta2, beta3 and beta4 are added to it; beta7 is the
      last beta subunit; two half-proteasomes then join.  Reported subcomplexes, each twice: the alpha ring, the alpha ring with
      beta2-beta3-beta4, the half without beta7, the half-proteasome (8).
  20S proteasome of Thermoplasma acidophilum (1PMA, 28 chains, 14 alpha and 14 beta).  Alpha subunits alone form rings, which are the
      template for the beta subunits (same review).  Reported subcomplexes: the two alpha rings and the two half-proteasomes (4).
Scores.  (1) Reported subcomplexes that are subcomplexes of the predicted tree, as in benchmark_test.py.  (2) Order of three, as for
complex I (../joinflow/analyse_7ard.py): over all triples of chains of three groups, the share in which the two that the known order
puts together first are together first.  Polymerase: one chain of each subassembly; known = Rpb3 with Rpb2 subassembly first.
Proteasome, ring: two alpha chains and one beta chain of one half; known = the two alpha first.  Proteasome, halves: two chains of one
half and one of the other; known = the two of the same half first.  One third is expected by chance for the first two.
Methods.  The size rules on the complete complexes.  PCJ, exact, on the polymerase and on one half-proteasome (the complete
proteasome has too many subcomplexes for the exact calculation): the most probable tree, the mean over trees drawn from the
distribution, with the weight of the article and with the join weight "time", and trees drawn uniformly.
Interfaces: pcjigsaw-contacts --buried-surface (large_networks.json).  Sizes within 2% count as equal for buried surface.

  python3 large_test.py   ->  large_test.json, large_test.txt"""
import sys, os, json, random, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B
CAP = 2000; SAMPLES = 4000
S = lambda x: frozenset(x)

def clusters_all(tree):
    out = []
    def walk(t):
        if isinstance(t, frozenset): return t
        s = walk(t[0]) | walk(t[1]); out.append(s); return s
    walk(tree); return out

def recovered(tree, reported):
    cl = set(clusters_all(tree)); return sum(1 for r in reported if r in cl)

def order3(tree, triples):
    """triples: (x, y, z) with x, y together first in the known order.  Share of triples where the smallest subcomplex holding x and y is smaller than those holding x, z and y, z."""
    cl = clusters_all(tree); size = {}
    def lca(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in size: size[k] = min(len(c) for c in cl if a in c and b in c)
        return size[k]
    return sum(1 for x, y, z in triples if lca(x, y) < min(lca(x, z), lca(y, z))) / len(triples)

def setup(pdb, d, both=False):
    ch = d["chains"]; adj = {c: set() for c in ch}
    for e in d["interfaces"]: adj[e["a"]].add(e["b"]); adj[e["b"]].add(e["a"])
    if pdb == "1WCM":
        g3, g2, g1, stalk = "CJKL", "BI", "AEFH", "DG"; core = g3 + g2 + g1
        rep = [S(g3), S(g2), S(g1), S(g3 + g2), S(core), S(stalk)]; tests = {"Rpb3 with Rpb2 subassembly first": [(x, y, z) for x in g3 for y in g2 for z in g1]}
        return ch, rep, tests, {"polymerase": (ch, rep, tests)}
    if pdb == "1RYP": alpha = set("ABCDEFG") | set("OPQRSTU")
    else: alpha = {c for c in ch if sum(1 for e in d["interfaces"] if c in (e["a"], e["b"])) and c in _alpha_1pma(d)}
    beta = set(ch) - alpha; rings = []
    todo = set(alpha)
    while todo:
        seen = {todo.pop()}; q = list(seen)
        while q:
            u = q.pop()
            for v in adj[u] & alpha - seen: seen.add(v); q.append(v)
        todo -= seen; rings.append(seen)
    # a fixed order of the two halves, whatever the order of the sets: for the yeast particle the half of chains O to 2 comes first, the half
    # scored in the runs reported in the manuscript; both halves are scored in proteasome_halves_test.py
    rings.sort(key=lambda r: min(r), reverse=(pdb == "1RYP"))
    assert len(rings) == 2 and all(len(r) == 7 for r in rings), [len(r) for r in rings]
    halves = []
    for r in rings:
        b = {c for c in beta if sum(len(adj[c] & r) for _ in [0]) > sum(len(adj[c] & o) for o in rings if o is not r)}; halves.append((r, b))
    assert all(len(b) == 7 for _, b in halves) and not (halves[0][1] & halves[1][1])
    rep = []
    for r, b in halves:
        rep += [S(r), S(r | b)]
        if pdb == "1RYP":
            b234 = b & (set("IJK") | set("WXY")); b7 = b & set("N2"); assert len(b234) == 3 and len(b7) == 1; rep += [S(r | b234), S((r | b) - b7)]
    ring_t = [(x, y, z) for r, b in halves for x, y in itertools.combinations(sorted(r), 2) for z in sorted(b)]
    (r0, b0), (r1, b1) = halves; h0, h1 = sorted(r0 | b0), sorted(r1 | b1); rng = random.Random(0)
    half_t = [(x, y, z) for x, y in itertools.combinations(h0, 2) for z in h1] + [(x, y, z) for x, y in itertools.combinations(h1, 2) for z in h0]; half_t = rng.sample(half_t, 2000)
    tests = {"two alpha before the beta": ring_t, "two of one half before the other half": half_t}
    sub = {}
    for q, (r, b) in enumerate(halves if both else halves[:1]):
        hc = [c for c in ch if c in r | b]; sub["half-proteasome" if q == 0 else "second half-proteasome"] = (hc, [x for x in rep if x < S(hc)], {"two alpha before the beta": [t for t in ring_t if set(t) <= set(hc)]})
    return ch, rep, tests, sub

def _alpha_1pma(d):
    # the alpha chains are those in contact with exactly two chains of their own ring and no chain of the other half's beta ring: taken from the lengths in evolution_networks.json
    ev = json.load(open(os.path.join(HERE, "evolution_networks.json")))["1PMA-assembly1.cif"]["chains"]; return {c for c, v in ev.items() if v["residues"] > 210}

if __name__ == "__main__":
    net = json.load(open(os.path.join(HERE, "large_networks.json"))); res = {}; L = []; rng = random.Random(1)
    def out(x): L.append(x); print(x, flush=True)
    for pdb, d in net.items():
        ch, rep, tests, sub = setup(pdb, d); res[pdb] = dict(chains=len(ch), interfaces=len(d["interfaces"]), reported=len(rep), size_rules={}, exact={})
        out(f"== {pdb}: {len(ch)} chains, {len(d['interfaces'])} interfaces, {len(rep)} reported subcomplexes")
        for col, tol in (("atom_pairs", 0.0), ("buried_surface", 0.02)):
            E = [(e["a"], e["b"], e[col]) for e in d["interfaces"]]
            for name, ts in (("pairwise size rule", B.pairwise_rule(ch, E, tol)[:CAP]), ("subcomplex size rule", B.subcomplex_rule(ch, E, None, tol)[:CAP])):
                r = dict(trees=len(ts), recovered=sum(recovered(t, rep) for t in ts) / len(ts), **{k: sum(order3(t, v) for t in ts[:200]) / len(ts[:200]) for k, v in tests.items()})
                res[pdb]["size_rules"][f"{name}, {col}"] = r; out(f"  {name:22s} {col:15s} trees {r['trees']:5d}  recovered {r['recovered']:.2f}/{len(rep)}  " + "  ".join(f"{k}: {r[k]:.3f}" for k in tests))
            for sname, (sc, srep, stests) in sub.items():
                Es = [e for e in E if e[0] in sc and e[1] in sc]; row = {}
                for jw, lab in (("interfaces", "PCJ"), ("time", "PCJ with time")):
                    opt, draw, trees, loops = B.pcj(sc, Es, jw); opt = opt[:CAP]; smp = [draw(True, rng) for _ in range(SAMPLES)]
                    row[lab + ", most probable"] = dict(trees=len(opt), recovered=sum(recovered(t, srep) for t in opt) / len(opt), **{k: sum(order3(t, v) for t in opt[:200]) / len(opt[:200]) for k, v in stests.items()})
                    row[lab + ", expected"] = dict(recovered=sum(recovered(t, srep) for t in smp) / len(smp), **{k: sum(order3(t, v) for t in smp[:1000]) / 1000 for k, v in stests.items()})
                    row[lab + ", support of each reported"] = [sum(1 for t in smp if r in set(clusters_all(t))) / len(smp) for r in srep]
                smp = [draw(False, rng) for _ in range(SAMPLES)]
                row["uniform, expected"] = dict(recovered=sum(recovered(t, srep) for t in smp) / len(smp), **{k: sum(order3(t, v) for t in smp[:1000]) / 1000 for k, v in stests.items()})
                row["uniform, support of each reported"] = [sum(1 for t in smp if r in set(clusters_all(t))) / len(smp) for r in srep]
                srows = {}
                for name, ts in (("pairwise size rule", B.pairwise_rule(sc, Es, tol)[:CAP]), ("subcomplex size rule", B.subcomplex_rule(sc, Es, None, tol)[:CAP])):
                    srows[name] = dict(trees=len(ts), recovered=sum(recovered(t, srep) for t in ts) / len(ts), **{k: sum(order3(t, v) for t in ts[:200]) / len(ts[:200]) for k, v in stests.items()})
                row.update(srows); res[pdb]["exact"][f"{sname}, {col}"] = dict(chains=len(sc), interfaces=len(Es), assembly_trees=trees, independent_loops=loops, reported=["+".join(sorted(r)) for r in srep], methods=row)
                out(f"  exact, {sname} ({len(sc)} chains, {len(Es)} interfaces, {trees} trees), {col}: {len(srep)} reported")
                for k, v in row.items():
                    if isinstance(v, dict): out(f"    {k:28s} recovered {v['recovered']:.2f}  " + "  ".join(f"{q}: {v[q]:.3f}" for q in stests))
                    else: out(f"    {k:40s} " + " ".join(f"{x:.3f}" for x in v))
    json.dump(res, open(os.path.join(HERE, "large_test.json"), "w"), indent=1); open(os.path.join(HERE, "large_test.txt"), "w").write("\n".join(L) + "\n")
