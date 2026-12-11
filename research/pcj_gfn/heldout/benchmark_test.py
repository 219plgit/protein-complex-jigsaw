"""Comparison with existing methods on the benchmark of Peterson et al. (2018, PLoS Comput Biol 14:e1005937): complexes of three to
seven chains with an assembly order known from experiment.

Rule, fixed before the calculation.  Interfaces: heavy atoms within 5 A, at least three residues in contact on each chain; size =
number of atom pairs.  Reported subcomplexes: those of Table 1 of Peterson et al., with their multiplicity; where the table gives
protein names (1S5B, 3VYT, 4HI0) a subcomplex is a composition, elsewhere a set of chains; where it gives alternative pathways
(3FH6) the best-matching alternative counts.  A method predicts one assembly tree; a reported subcomplex is recovered when it is
one of the subcomplexes of the tree.  Score of a complex: recovered / reported; "perfect" when all are recovered.  When a method
has several equally good trees (equal sizes of symmetric copies), the score is the mean over them.
Methods, all on the same interface tables:
  pairwise size rule     interfaces in descending order of size join the clusters of their two chains (Levy et al. 2008; Marsh et al.
                         2013; the "pairwise BSA" of Peterson et al., with atom pairs in place of buried surface)
  subcomplex size rule   at each step the two clusters with the largest total interface between them are joined (the "subcomplex BSA"
                         of Peterson et al., with atom pairs in place of buried surface)
  PCJ, most probable     the assembly tree of highest weight under the interface scores of the article
  PCJ, expected          the mean score of a tree drawn from the distribution of the article (sampled)
  PCJ with time          the same two quantities with the join weight "time" of pcjigsaw-analyse: the scores of the interfaces crossing
                         a join are summed and divided by the time of the join (a subcomplex of k chains is complete after k - 1
                         joins), so that early joins count more.  This weight was chosen after the first run of this benchmark had
                         shown that the weight of the article does not see the order of the joins; its result here is therefore a
                         description, not an independent test.
  uniform, expected      the mean score of a tree drawn uniformly from the allowed trees (sampled): what chance gives
The same three methods are run a second time with buried surface area in place of atom pairs (bsa_tables.py: Shrake and Rupley
surfaces; pairwise buried surface as the size and the score of an interface; for the subcomplex rule the buried surface of the join
itself, S(X) + S(Y) - S(XY)).  Surfaces of symmetric copies differ by numerical noise, so sizes within 2% of the largest are
taken as equal.  This rule was fixed before the surfaces were computed.
Published results of Peterson et al. (their Table 2: subcomplex BSA from buried surface, and Path-LZerD) are quoted beside these;
they were scored by their authors on the steps of the predicted pathway, a count that differs from ours for 3UKU and 4GWP.

  python3 benchmark_test.py   ->  benchmark_test.json"""
import sys, os, json, math, random, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, _Engine

def kinds(**kw): return {c: k for k, cs in kw.items() for c in cs}
# reported subcomplexes: a string of chains, or a dictionary of composition; a list of lists = alternative pathways
REPORTED = {
 "1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"],
 "3FH6": [["AB", "ABF"], ["AB", "ABG"], ["AB", "FG"]],
 "1S5B": [dict(B=2), dict(B=3), dict(A=1, B=3), dict(A=1, B=4)], "3VYT": [dict(C=1, D=1), dict(C=1, D=1), dict(E=2), dict(C=1, D=1, E=2)],
 "4HI0": [dict(F=1, H=1), dict(F=1, H=1), dict(G=2), dict(F=2, H=2)], "4IGC": ["AB", "ABC", "DE", "ABCDE"], "3UKU": ["CG", "DF", "ACDFG"], "4GWP": ["ABD", "ABCDG", "EF"],
 # the six further complexes of the benchmark (assembly 1 of each entry)
 "1ES7": [dict(a=2), dict(a=2, b=1)], "1GPQ": [dict(a=2), dict(a=2, c=1)], "1HEZ": [dict(L=1, H=1), dict(L=1, H=1), dict(L=1, H=1, E=1)], "1W88": ["ABCD"],
 "1DU3": [dict(d=2), dict(d=3), dict(a=1, d=3), dict(a=2, d=3)], "1RLB": [dict(t=2), dict(t=2), dict(t=4), dict(t=4, r=1)],
}
KIND = {"1S5B": kinds(A=["A"], B=["D", "E", "F", "G", "H"]), "3VYT": kinds(C=["A", "A-2"], D=["B", "B-2"], E=["C", "C-2"]), "4HI0": kinds(F=["A", "C"], H=["B", "D"], G=["E", "F"]),
        "1ES7": kinds(a=["A", "C"], b=["B", "D"]), "1GPQ": kinds(a=["A", "B"], c=["C", "D"]), "1HEZ": kinds(L=["A", "C"], H=["B", "D"], E=["E"]), "1DU3": kinds(d=["D", "E", "F"], a=["A", "B", "C"]),
        "1RLB": kinds(t=["A", "B", "C", "D"], r=["E", "F"])}
HELD = {"1S5B": ("1S5B.cif", None), "3VYT": ("3VYT-assembly1.cif", None), "4HI0": ("4HI0.cif", None), "4IGC": ("4IGC.cif", ["A", "B", "C", "D", "E", "X"]), "3UKU": ("3UKU.cif", None), "4GWP": ("4GWP.cif", None)}
CAP = 20000; SAMPLES = 20000

def clusters_of(tree):
    """tree: nested pairs of frozensets -> the multi-chain subcomplexes below the root."""
    out = []
    def walk(t, top):
        if isinstance(t, frozenset): return t
        s = walk(t[0], False) | walk(t[1], False)
        if not top: out.append(s)
        return s
    walk(tree, True); return out

def score(clusters, reported, kind):
    alts = reported if isinstance(reported[0], list) else [reported]; best = (-1.0, 0, 0)
    for alt in alts:
        free = list(clusters); hit = 0
        for r in sorted(alt, key=lambda r: -(sum(r.values()) if isinstance(r, dict) else len(r))):
            for c in free:
                ok = (c == frozenset(r)) if isinstance(r, str) else (sorted(kind[x] for x in c) == sorted(k for k, q in r.items() for _ in range(q)))
                if ok: free.remove(c); hit += 1; break
        if hit / len(alt) > best[0]: best = (hit / len(alt), hit, len(alt))
    return best

def pairwise_rule(chains, E, tol=0.0):
    """All trees that the descending order of interface sizes gives (ties in size are taken in every order, up to CAP)."""
    out = []
    def go(parts, edges):
        if len(out) >= CAP: return
        if len({id(v) for v in parts.values()}) == 1: out.append(next(iter(parts.values()))); return
        live = [(s, a, b) for s, a, b in edges if parts[a] is not parts[b]]
        top = max(s for s, _, _ in live)
        for s, a, b in live:
            if s < top * (1 - tol): continue
            p = dict(parts); new = (p[a], p[b]); members = _leaves(new)
            for x in members: p[x] = new
            go(p, [e for e in live if (e[1], e[2]) != (a, b)])
    go({c: frozenset([c]) for c in chains}, [(s, a, b) for a, b, s in E]); return out

def _leaves(t): return t if isinstance(t, frozenset) else _leaves(t[0]) | _leaves(t[1])

def subcomplex_rule(chains, E, join=None, tol=0.0):
    """join(A, B): size of the join of two sets of chains (default: the summed size of the interfaces between them)."""
    out = []
    if join is None: join = lambda A, B: sum(v for a, b, v in E if (a in A and b in B) or (a in B and b in A))
    touch = lambda A, B: any((a in A and b in B) or (a in B and b in A) for a, b, _ in E)
    def go(nodes):
        if len(out) >= CAP: return
        if len(nodes) == 1: out.append(nodes[0]); return
        best = []
        for i in range(len(nodes)):
            for k in range(i + 1, len(nodes)):
                A, B = _leaves(nodes[i]), _leaves(nodes[k])
                if touch(A, B): best.append((join(A, B), i, k))
        top = max(s for s, _, _ in best); best = [(i, k) for s, i, k in best if s >= top * (1 - tol)]
        for i, k in best: go([n for q, n in enumerate(nodes) if q not in (i, k)] + [(nodes[i], nodes[k])])
    go([frozenset([c]) for c in chains]); return out

def pcj(chains, E, join_weight="interfaces"):
    m = Model(chains, [(a, b) for a, b, _ in E], scores={frozenset((a, b)): s for a, b, s in E}, join_weight=join_weight); eng = _Engine(m); md = eng.modular(); valid, EC, EW, F, Z = md["valid"], md["EC"], md["EW"], md["F"], md["Z"]
    def splits(mk):
        anchor = mk & -mk; rest = mk ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = mk ^ a
            if b and valid[a] and valid[b]:
                c = EC[mk] - EC[a] - EC[b]
                if c and F[a] and F[b]: yield a, b, (EW[mk] - EW[a] - EW[b]) * eng.jf(mk, c)
            if sub == 0: break
            sub = (sub - 1) & rest
    best = {}
    for mk in md["order"]:
        best[mk] = 0.0 if mk & (mk - 1) == 0 else max(lw + best[a] + best[b] for a, b, lw in splits(mk))
    fs = lambda mk: frozenset(eng.names(mk))
    def optimal(mk):
        if mk & (mk - 1) == 0: return [fs(mk)]
        out = []
        for a, b, lw in splits(mk):
            if abs(lw + best[a] + best[b] - best[mk]) < 1e-9:
                for ta in optimal(a):
                    for tb in optimal(b):
                        out.append((ta, tb))
                        if len(out) >= CAP: return out
        return out
    def draw(mk, weighted, rng):
        if mk & (mk - 1) == 0: return fs(mk)
        opts = [(a, b, (math.exp(lw) * Z[a] * Z[b]) if weighted else F[a] * F[b]) for a, b, lw in splits(mk)]; x = rng.random() * sum(o[2] for o in opts)
        for a, b, w in opts:
            x -= w
            if x <= 0: break
        return (draw(a, weighted, rng), draw(b, weighted, rng))
    return optimal(eng.full), (lambda w, rng: draw(eng.full, w, rng)), F[eng.full], len(m.interfaces) - len(chains) + 1

def run(tables, bsa=None):
    rng = random.Random(1); out = {}
    for pdb, (chains, E) in tables.items():
        join = None; tol = 0.0
        if bsa is not None:
            if pdb not in bsa: continue
            B = bsa[pdb]; Sf = {frozenset(k.split("+")): v for k, v in B["surface"].items()}; E = [(e["a"], e["b"], e["buried_surface"]) for e in B["interfaces"]]
            join = lambda X, Y: Sf[frozenset(X)] + Sf[frozenset(Y)] - Sf[frozenset(X) | frozenset(Y)]; tol = 0.02
        rep = REPORTED[pdb]; kind = KIND.get(pdb, {c: c for c in chains})
        if rep is None: continue
        opt, draw, trees, loops = pcj(chains, E); row = dict(chains=len(chains), interfaces=len(E), independent_loops=loops, assembly_trees=trees)
        for name, ts in (("pairwise size rule", pairwise_rule(chains, E, tol)), ("subcomplex size rule", subcomplex_rule(chains, E, join, tol)), ("PCJ, most probable", opt)):
            sc = [score(clusters_of(t), rep, kind) for t in ts]; row[name] = dict(trees=len(ts), recovered=sum(s[1] for s in sc) / len(sc), reported=sc[0][2], perfect=sum(s[1] == s[2] for s in sc) / len(sc))
        optT, drawT, _, _ = pcj(chains, E, "time"); sc = [score(clusters_of(t), rep, kind) for t in optT]
        row["PCJ with time, most probable"] = dict(trees=len(optT), recovered=sum(s[1] for s in sc) / len(sc), reported=sc[0][2], perfect=sum(s[1] == s[2] for s in sc) / len(sc))
        for name, d, w in (("PCJ, expected", draw, True), ("PCJ with time, expected", drawT, True), ("uniform, expected", draw, False)):
            sc = [score(clusters_of(d(w, rng)), rep, kind) for _ in range(SAMPLES)]; row[name] = dict(recovered=sum(s[1] for s in sc) / len(sc), reported=sc[0][2], perfect=sum(s[1] == s[2] for s in sc) / len(sc))
        out[pdb] = row
    return out

if __name__ == "__main__":
    pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); T = {}
    for p, d in pilot.items(): T[p] = (list(d["chains"]), [(d["chains"][e["i"]], d["chains"][e["j"]], e["atom_pairs"]) for e in d["interfaces"]])
    for p, (f, use) in HELD.items():
        d = held[f]; ch = [c for c in d["chains"] if use is None or c in use]; T[p] = (ch, [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch])
    extra = os.path.join(HERE, "benchmark_networks.json")
    if os.path.exists(extra):
        for p, d in json.load(open(extra)).items(): T[p] = (list(d["chains"]), [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"]])
    T = {p: v for p, v in T.items() if p in REPORTED}
    pub = json.load(open(os.path.join(HERE, "peterson2018_table2.json"))); M = ["pairwise size rule", "subcomplex size rule", "PCJ, most probable", "PCJ with time, most probable", "PCJ, expected", "PCJ with time, expected", "uniform, expected"]
    P = ["subcomplex BSA", "final generation, GOAP", "consensus, GOAP", "lowest RMSD, OPUS-PSP"]; res = {}
    bp = os.path.join(HERE, "bsa_tables.json"); runs = [("atom pairs", None)] + ([("buried surface", json.load(open(bp)))] if os.path.exists(bp) else [])
    for label, bsa in runs:
        r = run(T, bsa)
        tot = {m: dict(recovered=sum(v[m]["recovered"] for v in r.values()), reported=sum(v[m]["reported"] for v in r.values()), perfect=sum(v[m]["perfect"] for v in r.values()), complexes=len(r)) for m in M}
        pt = {m: dict(steps_correct=sum(pub[k][m][0] for k in r), steps=sum(pub[k][m][1] for k in r), perfect=sum(pub[k][m][0] == pub[k][m][1] for k in r), complexes=len(r)) for m in P}
        loopfree = [k for k, v in r.items() if v["independent_loops"] == 0]
        res[label] = dict(complexes=r, totals=tot, totals_without_loops={m: dict(recovered=sum(r[k][m]["recovered"] for k in loopfree), reported=sum(r[k][m]["reported"] for k in loopfree), complexes=len(loopfree)) for m in M},
                          totals_with_loops={m: dict(recovered=sum(r[k][m]["recovered"] for k in r if k not in loopfree), reported=sum(r[k][m]["reported"] for k in r if k not in loopfree), complexes=len(r) - len(loopfree)) for m in M},
                          published_by_Peterson_et_al=dict(per_complex={k: {m: pub[k][m] for m in P} for k in r}, totals=pt))
        print("\n== interface size and score:", label)
        print(f"{'':6s}" + "".join(f"{m[:22]:>24s}" for m in M) + "   | published: " + "; ".join(P))
        for k, v in r.items(): print(f"{k:6s}" + "".join(f"{v[m]['recovered']:>17.2f}/{v[m]['reported']:<2d} {v[m]['perfect']:.2f}" for m in M) + "   | " + "  ".join(f"{pub[k][m][0]}/{pub[k][m][1]}" for m in P) + f"   loops {v['independent_loops']} trees {v['assembly_trees']}")
        print("total " + "".join(f"{tot[m]['recovered']:>17.2f}/{tot[m]['reported']:<2d} {tot[m]['perfect']:.2f}" for m in M) + "   | " + "  ".join(f"{pt[m]['steps_correct']}/{pt[m]['steps']} ({pt[m]['perfect']})" for m in P))
        print("no loop " + str({m[:14]: round(v["recovered"], 2) for m, v in res[label]["totals_without_loops"].items()}), "of", res[label]["totals_without_loops"][M[0]]["reported"], "| loops " + str({m[:14]: round(v["recovered"], 2) for m, v in res[label]["totals_with_loops"].items()}), "of", res[label]["totals_with_loops"][M[0]]["reported"])
    json.dump(res, open(os.path.join(HERE, "benchmark_test.json"), "w"), indent=1)
