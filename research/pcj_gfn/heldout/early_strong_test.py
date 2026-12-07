"""Hypothesis: the subunits that come together first are bound by larger interfaces than those that join last.
Rule, written before the calculation.  For each complex with reported intermediates, every interface gets a closing step: the
number of chains of the smallest reported intermediate that contains both of its chains (the complete complex if none does).
Per complex: Spearman correlation between interface size (atom pairs at 5 A) and closing step; the hypothesis predicts a negative
correlation.  Summary: sign test over the complexes in which the correlation is defined.  Also, per complex, the mean size of
the interfaces closed at the earliest step against those closed only in the complete complex."""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout_test as H

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(x, y):
    rx, ry = rank(x), rank(y); mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = sum((a - mx) ** 2 for a in rx); sy = sum((b - my) ** 2 for b in ry)
    return None if sx == 0 or sy == 0 else sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sx * sy)
def sign(w, l):
    n = w + l; return sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= math.comb(n, w)) / 2 ** n if n else 1.0

def connected(s, E):
    s = set(s); seen = {next(iter(s))}; todo = list(seen)
    while todo:
        x = todo.pop()
        for a, b, _ in E:
            for p, q in ((a, b), (b, a)):
                if p == x and q in s and q not in seen: seen.add(q); todo.append(q)
    return seen == s

def analyse(cases):
    out = {}
    for name, (chains, E, sets) in cases.items():
        n = len(chains); sets = [set(s) for s in sets if len(s) < n and connected(s, E)]
        size = [s for _, _, s in E]; step = [min([len(t) for t in sets if a in t and b in t] or [n]) for a, b, _ in E]
        first = min(step); early = [s for s, t in zip(size, step) if t == first]; last = [s for s, t in zip(size, step) if t == n]
        out[name] = dict(chains=n, interfaces=len(E), spearman=spearman(size, step), mean_size_earliest_step=sum(early) / len(early), mean_size_final_step=(sum(last) / len(last) if last and first < n else None),
                         interfaces_by_step=sorted(zip(step, size)))
    return out

if __name__ == "__main__":
    net = json.load(open(sys.argv[1])); pilot = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "composition", "ss_score.json"))); held = {}
    for pdb, (f, which, use, kind, reported) in H.SETS.items():
        d = net[f]; chains = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in chains and e["b"] in chains]; sets = []
        for label, spec in reported:
            if spec == "minus R2": sets += [[c for c in chains if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
            elif isinstance(spec, dict): sets += [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in chains if kind[c] == k], q) for k, q in spec.items()])]
            else: sets += [list(x) for x in spec]
        held[pdb] = (chains, E, sets)
    QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
    pc = {p: (pilot[p]["chains"], [(pilot[p]["chains"][e["i"]], pilot[p]["chains"][e["j"]], e["atom_pairs"]) for e in pilot[p]["interfaces"]], [list(q) for q in qs]) for p, qs in QUERY.items()}
    res = dict(heldout=analyse(held), pilot=analyse(pc)); summ = {}
    for key, keys in (("heldout", list(held)), ("heldout_set_A", [k for k in held if H.SETS[k][1] == "A"]), ("heldout_set_B", [k for k in held if H.SETS[k][1] == "B"]), ("pilot", list(pc)), ("all", list(held) + list(pc))):
        rows = [(res["heldout"].get(k) or res["pilot"][k]) for k in keys]; rs = [r["spearman"] for r in rows if r["spearman"] is not None]
        neg = sum(x < -1e-12 for x in rs); pos = sum(x > 1e-12 for x in rs); mm = [(r["mean_size_earliest_step"], r["mean_size_final_step"]) for r in rows if r["mean_size_final_step"] is not None]
        summ[key] = dict(complexes=len(rows), correlation_defined=len(rs), negative_as_predicted=neg, positive=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=sorted(rs)[len(rs) // 2] if rs else None,
                         earliest_larger_than_final=sum(a > b for a, b in mm), of=len(mm), median_ratio_earliest_to_final=sorted(a / b for a, b in mm)[len(mm) // 2] if mm else None)
    res["summary"] = summ; json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "early_strong_test.json"), "w"), indent=1)
    for grp in ("heldout", "pilot"):
        for k, v in res[grp].items(): print(grp, k, f"chains {v['chains']} interfaces {v['interfaces']} spearman {v['spearman'] if v['spearman'] is None else round(v['spearman'], 2)}  earliest {v['mean_size_earliest_step']:.0f} final {v['mean_size_final_step'] if v['mean_size_final_step'] is None else round(v['mean_size_final_step'])}  ", v["interfaces_by_step"])
    for k, v in summ.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
