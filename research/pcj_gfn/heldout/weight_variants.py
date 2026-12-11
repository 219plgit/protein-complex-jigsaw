"""Does another form of the join weight do better on the benchmark of Peterson et al. (2018)?  A record of what was tried.

Every assembly tree of each of the 21 complexes is listed, and the tree of highest weight is scored as in benchmark_test.py.
Varied: how the size of an interface enters (engine = the standardised score of pcjigsaw-analyse; z = the same without floor and
cap; rel = size / mean size; logrel; rank) and how the time of a join enters (published = the weight of the article; time k-1 =
the join weight "time"; depth of the join in the tree; steeper and flatter forms; and, in the second part, one clock for the
whole complex: the joins are put in the best order and the join made at step t is divided by a function of t).
Buried surfaces within 2% of each other are set equal first.  Result: 23 to 38 of 52 reported subcomplexes (the control "sum", which does not see time, gives the chance value 15.5), against 36.8 for the
subcomplex size rule and 33 for the join weight "time"; the best form differs between atom pairs and buried surface, so none was
adopted.  These forms were compared on the benchmark itself: the table is a description, not a test.

  python3 weight_variants.py   ->  weight_variants.txt"""
import sys, os, json, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B
pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); T = {}
for p, d in pilot.items(): T[p] = (list(d["chains"]), [(d["chains"][e["i"]], d["chains"][e["j"]], e["atom_pairs"]) for e in d["interfaces"]])
for p, (f, use) in B.HELD.items():
    d = held[f]; ch = [c for c in d["chains"] if use is None or c in use]; T[p] = (ch, [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch])
for p, d in json.load(open(os.path.join(HERE, "benchmark_networks.json"))).items(): T[p] = (list(d["chains"]), [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"]])
T = {p: v for p, v in T.items() if p in B.REPORTED}
bsa = json.load(open(os.path.join(HERE, "bsa_tables.json")))

def quant(E, tol=0.02):
    v = sorted(set(s for _, _, s in E), reverse=True); groups = []
    for x in v:
        if groups and x >= groups[-1][0] * (1 - tol): groups[-1].append(x)
        else: groups.append([x])
    m = {x: sum(g) / len(g) for g in groups for x in g}; return [(a, b, m[s]) for a, b, s in E]

def transform(E, how):
    s = [x for _, _, x in E]; n = len(s)
    if how == "engine":
        x = [math.log1p(v) for v in s]; mu = sum(x) / n; sd = math.sqrt(sum((q - mu) ** 2 for q in x) / n); sd = max(sd, 1.0); f = [max(-1.5, min(1.5, (q - mu) / sd)) for q in x]
    elif how == "z":
        x = [math.log1p(v) for v in s]; mu = sum(x) / n; sd = math.sqrt(sum((q - mu) ** 2 for q in x) / n) or 1.0; f = [(q - mu) / sd for q in x]
    elif how == "rel": mu = sum(s) / n; f = [v / mu for v in s]
    elif how == "logrel": x = [math.log1p(v) for v in s]; mu = sum(x) / n; f = [q / mu for q in x]
    elif how == "rank": o = sorted(set(s)); f = [(o.index(v) + 1) / len(o) for v in s]
    return [(a, b, q) for (a, b, _), q in zip(E, f)]

def trees(chains, E, jw):
    """all assembly trees with total log weight; jw(k, c, depth) multiplies the crossing sum"""
    idx = {c: i for i, c in enumerate(chains)}; n = len(chains); adj = [0] * n; W = {}
    for a, b, s in E: adj[idx[a]] |= 1 << idx[b]; adj[idx[b]] |= 1 << idx[a]; W[(idx[a], idx[b])] = s
    def conn(m):
        seen = m & -m; fr = seen
        while fr:
            i = fr.bit_length() - 1; fr ^= 1 << i; new = adj[i] & m & ~seen; seen |= new; fr |= new
        return seen == m
    def cross(a, b):
        tot = 0.0; c = 0
        for (i, j), s in W.items():
            if ((a >> i) & 1 and (b >> j) & 1) or ((b >> i) & 1 and (a >> j) & 1): tot += s; c += 1
        return tot, c
    memo = {}
    def go(m):  # list of (tree, logw, depth)
        if m in memo: return memo[m]
        if m & (m - 1) == 0: memo[m] = [(frozenset([chains[m.bit_length() - 1]]), 0.0, 0)]; return memo[m]
        out = []; anchor = m & -m; rest = m ^ anchor; sub = rest
        while True:
            a = sub | anchor; b = m ^ a
            if b and conn(a) and conn(b):
                tot, c = cross(a, b)
                if c:
                    for ta, wa, da in go(a):
                        for tb, wb, db in go(b):
                            d = max(da, db) + 1; out.append(((ta, tb), wa + wb + tot * jw(bin(m).count("1"), c, d), d))
            if sub == 0: break
            sub = (sub - 1) & rest
        memo[m] = out; return out
    return go((1 << n) - 1)

JW = {"published": lambda k, c, d: math.log1p(c) / c, "time k-1": lambda k, c, d: 1 / (k - 1), "time depth": lambda k, c, d: 1 / d, "sum": lambda k, c, d: 1.0,
      "time (k-1)^2": lambda k, c, d: 1 / (k - 1) ** 2, "time sqrt": lambda k, c, d: 1 / math.sqrt(k - 1), "time log": lambda k, c, d: 1 / math.log2(k)}
def joins(t, out):
    if isinstance(t, frozenset): return t
    a = joins(t[0], out); b = joins(t[1], out); out.append((a, b)); return a | b
def hist_best(t, E, disc):
    js = []; joins(t, js); cr = [sum(s for a, b, s in E if (a in A and b in Bq) or (a in Bq and b in A)) for A, Bq in js]; n = len(js)
    dep = [[k for k in range(n) if (js[k][0] | js[k][1]) < (js[i][0] | js[i][1])] for i in range(n)]; best = -1e18
    for p in itertools.permutations(range(n)):
        pos = {j: i for i, j in enumerate(p)}
        if all(pos[k] < pos[i] for i in range(n) for k in dep[i]): best = max(best, sum(cr[j] * disc(pos[j] + 1) for j in range(n)))
    return best

if __name__ == '__main__':
    L = []
    def out(x): L.append(x); print(x, flush=True)
    for label in ("atom pairs", "buried surface"):
        for tr in ("engine", "z", "rel", "logrel", "rank"):
            for jn, jw in JW.items():
                tot = perf = 0.0; per = {}
                for pdb, (chains, E) in T.items():
                    if label == "buried surface": E = [(e["a"], e["b"], e["buried_surface"]) for e in bsa[pdb]["interfaces"]]
                    E = transform(quant(E), tr); ts = trees(chains, E, jw); best = max(w for _, w, _ in ts); opt = [t for t, w, _ in ts if w >= best - 1e-9 * max(1, abs(best))]
                    rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in chains}); sc = [B.score(B.clusters_of(t), rep, kind) for t in opt]
                    r = sum(s[1] for s in sc) / len(sc); tot += r; perf += sum(s[1] == s[2] for s in sc) / len(sc); per[pdb] = round(r, 2)
                out(f"{label:15s} {tr:7s} {jn:13s} {tot:6.2f} perfect {perf:5.2f}")
    D = {"1/t": lambda t: 1 / t, "1/sqrt t": lambda t: 1 / math.sqrt(t), "1/log2(t+1)": lambda t: 1 / math.log2(t + 1), "1/t^2": lambda t: 1 / t ** 2}
    for label in ("atom pairs", "buried surface"):
        for tr in ("engine", "rel", "rank"):
            for dn, disc in D.items():
                tot = perf = 0.0; per = {}
                for pdb, (chains, E) in T.items():
                    if label == "buried surface": E = [(e["a"], e["b"], e["buried_surface"]) for e in bsa[pdb]["interfaces"]]
                    E = transform(quant(E), tr); ts = trees(chains, E, lambda k, c, d: 0.0); sc0 = [(t, hist_best(t, E, disc)) for t, _, _ in ts]; best = max(w for _, w in sc0); opt = [t for t, w in sc0 if w >= best - 1e-9 * max(1, abs(best))]
                    rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in chains}); sc = [B.score(B.clusters_of(t), rep, kind) for t in opt]
                    r = sum(s[1] for s in sc) / len(sc); tot += r; perf += sum(s[1] == s[2] for s in sc) / len(sc); per[pdb] = round(r, 2)
                out(f"{label:15s} {tr:7s} one clock {dn:12s} {tot:6.2f} perfect {perf:5.2f}")
    open(os.path.join(HERE, 'weight_variants.txt'), 'w').write('\n'.join(L) + '\n')
