"""Second weighting, fixed before the calculation: a weight on every intermediate, exp(lambda * sum of the scores of the interfaces
inside it), score = atom pairs / mean atom pairs of the complex.  Large interfaces closed early are then favoured.
Same test as heldout_test.py: percentile of each reported intermediate among allowed subcomplexes of the same size, against uniform
tree weights; lambda = 0.5, 1, 2, all reported.  Ten held-out complexes (already seen: exploratory) and the nine of the pilot."""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout_test as H
from heldout_test import Model, _Engine

def logsumexp(xs):
    m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))

def supports(chains, E, lam):
    """Exact support of every allowed subcomplex when a tree is weighted by the product, over its subcomplexes, of
    exp(lam * internal score).  lam = 0 gives uniform tree weights."""
    n = len(chains); ix = {c: i for i, c in enumerate(chains)}; mean = sum(s for _, _, s in E) / len(E)
    nb = [0] * n; es = []
    for a, b, s in E: nb[ix[a]] |= 1 << ix[b]; nb[ix[b]] |= 1 << ix[a]; es.append(((1 << ix[a]) | (1 << ix[b]), s / mean))
    full = (1 << n) - 1
    def connected(m):
        seen = m & -m; todo = seen
        while todo:
            q = todo & -todo; todo -= q; new = nb[q.bit_length() - 1] & m & ~seen; seen |= new; todo |= new
        return seen == m
    conn = [m for m in range(1, full + 1) if connected(m)]; cs = set(conn)
    phi = {m: (lam * sum(s for em, s in es if em & m == em) if m & (m - 1) else 0.0) for m in conn}
    order = sorted(conn, key=lambda m: bin(m).count("1")); logZ = {}; splits = {}
    for m in order:
        if m & (m - 1) == 0: logZ[m] = 0.0; continue
        low = m & -m; rest = m ^ low; sub = rest; sp = []
        while True:                                   # every split with `low` in part a
            a = low | sub; b = m ^ a
            if b and a in cs and b in cs: sp.append((a, b))
            if sub == 0: break
            sub = (sub - 1) & rest
        splits[m] = sp
        logZ[m] = phi[m] + logsumexp([logZ[a] + logZ[b] for a, b in sp]) if sp else -math.inf
    out = {m: -math.inf for m in conn}; out[full] = 0.0
    for m in reversed(order):
        if m & (m - 1) == 0 or out[m] == -math.inf: continue
        for a, b in splits[m]:
            base = out[m] + phi[m]
            for x, y in ((a, b), (b, a)):
                v = base + logZ[y]; out[x] = v if out[x] == -math.inf else logsumexp([out[x], v])
    return {m: math.exp(out[m] + logZ[m] - logZ[full]) for m in conn if m != full}, ix

def percentiles(S, masks):
    by = {}
    for m in S: by.setdefault(bin(m).count("1"), []).append(m)
    res = []
    for m in masks:
        alt = by[bin(m).count("1")]; lo = sum(1 for x in alt if S[x] < S[m] - 1e-12); eq = sum(1 for x in alt if abs(S[x] - S[m]) <= 1e-12)
        res.append(((lo + 0.5 * eq) / len(alt), 1 + sum(1 for x in alt if S[x] > S[m] + 1e-12)))
    return sum(p for p, _ in res) / len(res), min(r for _, r in res)

def sign(w, l):
    n = w + l; return sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= math.comb(n, w)) / 2 ** n if n else 1.0

LAMS = (0.0, 0.5, 1.0, 2.0)
def evaluate(cases):
    """cases: {name: (chains, E, [list of lists of chain sets])}"""
    out = {}
    for name, (chains, E, reported) in cases.items():
        row = {}
        for lam in LAMS:
            S, ix = supports(chains, E, lam); per = []
            for label, sets in reported:
                masks = [sum(1 << ix[c] for c in s) for s in sets]; masks = [m for m in masks if m in S]
                if masks: per.append((label,) + percentiles(S, masks))
            row[lam] = dict(mean_percentile=sum(p for _, p, _ in per) / len(per), intermediates=[dict(intermediate=l, percentile=p, best_rank=r) for l, p, r in per])
        out[name] = row
    return out

def summarise(res):
    s = {}
    for lam in LAMS[1:]:
        w = sum(res[k][lam]["mean_percentile"] > res[k][0.0]["mean_percentile"] + 1e-9 for k in res); l = sum(res[k][lam]["mean_percentile"] < res[k][0.0]["mean_percentile"] - 1e-9 for k in res)
        rows = [(a["percentile"], b["percentile"]) for k in res for a, b in zip(res[k][lam]["intermediates"], res[k][0.0]["intermediates"])]
        s[lam] = dict(complexes=len(res), better_than_uniform=w, worse=l, ties=len(res) - w - l, sign_test_p=sign(w, l), mean_percentile=sum(res[k][lam]["mean_percentile"] for k in res) / len(res),
                      mean_percentile_uniform=sum(res[k][0.0]["mean_percentile"] for k in res) / len(res), intermediates=len(rows), intermediates_better=sum(a > b + 1e-9 for a, b in rows), intermediates_worse=sum(a < b - 1e-9 for a, b in rows),
                      top_ranked=sum(x["best_rank"] == 1 for k in res for x in res[k][lam]["intermediates"]), top_ranked_uniform=sum(x["best_rank"] == 1 for k in res for x in res[k][0.0]["intermediates"]))
    return s

if __name__ == "__main__":
    net = json.load(open(sys.argv[1])); pilot = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "composition", "ss_score.json"))); cases = {}
    for pdb, (f, which, use, kind, reported) in H.SETS.items():
        d = net[f]; chains = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in chains and e["b"] in chains]; rep = []
        for label, spec in reported:
            if spec == "minus R2": sets = [[c for c in chains if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
            elif isinstance(spec, dict): sets = [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in chains if kind[c] == k], q) for k, q in spec.items()])]
            else: sets = [list(x) for x in spec]
            rep.append((label, sets))
        cases[pdb] = (chains, E, rep)
    # check: lambda = 0 reproduces the uniform supports of the tool
    for pdb, (chains, E, rep) in cases.items():
        S, ix = supports(chains, E, 0.0); eng = _Engine(Model(chains, [(a, b) for a, b, _ in E])); ref = eng.all_supports()
        assert max(abs(S[m] - ref[m][0]) for m in ref) < 1e-9 and {m for m in S if m & (m - 1)} == set(ref), pdb
    QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
    pc = {}
    for pdb, qs in QUERY.items():
        d = pilot[pdb]; names = d["chains"]; pc[pdb] = (names, [(names[e["i"]], names[e["j"]], e["atom_pairs"]) for e in d["interfaces"]], [(q, [list(q)]) for q in qs])
    r1 = evaluate(cases); r2 = evaluate(pc)
    A = {k: v for k, v in r1.items() if H.SETS[k][1] == "A"}; B = {k: v for k, v in r1.items() if H.SETS[k][1] == "B"}
    res = dict(heldout=r1, pilot=r2, summary=dict(heldout_all=summarise(r1), heldout_set_A=summarise(A), heldout_set_B=summarise(B), pilot=summarise(r2)))
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "cohesion_test.json"), "w"), indent=1)
    for k, v in r1.items(): print(k, H.SETS[k][1], " ".join(f"lam{l}: {v[l]['mean_percentile']:.3f}" for l in LAMS))
    for k, v in r2.items(): print("pilot", k, " ".join(f"lam{l}: {v[l]['mean_percentile']:.3f}" for l in LAMS))
    for k, v in res["summary"].items():
        for lam, s in v.items(): print(k, "lambda", lam, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in s.items()})
