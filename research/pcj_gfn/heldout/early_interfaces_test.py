"""Which properties of an interface go with closing early?  An analysis of single interfaces, beside the trees of the other tests.

For each of the 25 complexes with reported subcomplexes (benchmark_test.py and independent_test.py), every interface gets a closing
step: the number of chains of the smallest reported subcomplex that contains both of its chains (the complete complex if none does),
as in early_strong_test.py.  Per complex, the Spearman correlation between the closing step and each property; a property that goes
with closing early has a negative correlation.  Summary: number of complexes with a negative and with a positive correlation, sign
test, median.  To see what a property adds to size, the same is done for its residual: the property minus the straight line on the
logarithm of buried surface fitted over all interfaces of the 25 complexes.
Properties: buried surface; roughness (fractal_features.json); apolar, hot-spot and uncharged fractions (composition_features.json);
hydrogen bonds and their density, the least compact chain (hbond_disorder_features.json).

  python3 early_interfaces_test.py   ->  early_interfaces_test.json, early_interfaces_test.txt"""
import sys, os, json, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B, composition_test as CT
from heldout_test import SETS
from early_strong_test import spearman, sign, connected
ld = lambda f: json.load(open(os.path.join(HERE, f)))
bsa, ind, FR, CO, HB = ld("bsa_tables.json"), ld("independent_networks.json"), ld("fractal_features.json"), ld("composition_features.json"), ld("hbond_disorder_features.json")
cases = {}
for pdb, d in bsa.items():
    ch = d["chains"]; E = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; kind = B.KIND.get(pdb, {c: c for c in ch}); rep = B.REPORTED[pdb]; sets = []
    for r in (sum(rep, []) if isinstance(rep[0], list) else rep):
        if isinstance(r, str): sets.append(list(r))
        else: sets += [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in ch if kind[c] == k], q) for k, q in r.items()])]
    cases[pdb] = (ch, E, sets)
for pdb, d in ind.items():
    ch = d["chains"]; E = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]; _, _, _, kind, reported = SETS[pdb]; sets = []
    for label, spec in reported:
        if spec == "minus R2": sets += [[c for c in ch if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
        elif isinstance(spec, dict): sets += [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in ch if kind[c] == k], q) for k, q in spec.items()])]
        else: sets += [list(x) for x in spec]
    cases[pdb] = (ch, E, sets)
rows = {}
for pdb, (ch, E, sets) in cases.items():
    n = len(ch); sets = [set(s) for s in sets if len(set(s)) < n and connected(s, E)]; fr = {frozenset((x["a"], x["b"])): x for x in FR[pdb]}; co = {frozenset((x["a"], x["b"])): x for x in CO[pdb]}
    hb = {frozenset((x["a"], x["b"])): x for x in HB[pdb]["interfaces"]}; cr = HB[pdb]["chains"]; rows[pdb] = []
    for a, b, s in E:
        k = frozenset((a, b)); res = co[k]["residues"]
        rows[pdb].append(dict(step=min([len(t) for t in sets if a in t and b in t] or [n]), **{"buried surface": s, "roughness": fr[k]["fractal_dimension"], "apolar fraction": CT.frac(res, lambda q: q not in CT.POLAR), "hot-spot fraction": CT.frac(res, lambda q: q in CT.HOT),
                              "uncharged fraction": 1 - CT.frac(res, lambda q: q in CT.CH), "hydrogen bonds": hb[k]["hydrogen_bonds"], "hydrogen-bond density": 100.0 * hb[k]["hydrogen_bonds"] / s, "least compact chain": max(cr[a]["compactness_ratio"], cr[b]["compactness_ratio"])}))
PROPS = [k for k in next(iter(rows.values()))[0] if k != "step"]; allr = [r for v in rows.values() for r in v]; lx = [math.log(r["buried surface"]) for r in allr]; mx = sum(lx) / len(lx); fit = {}
for p in PROPS[1:]:
    y = [r[p] for r in allr]; my = sum(y) / len(y); b1 = sum((x - mx) * (v - my) for x, v in zip(lx, y)) / sum((x - mx) ** 2 for x in lx); fit[p] = (my - b1 * mx, b1)
L = []; out = lambda x: (L.append(x), print(x))[0]; res = {}
out(f"{len(rows)} complexes, {len(allr)} interfaces.  Correlation with the closing step, per complex: negative = goes with closing early")
out(f"{'property':34s} {'negative':>9s} {'positive':>9s} {'sign test p':>12s} {'median':>8s}   {'with size':>10s}")
for p in PROPS + [q + ", beyond size" for q in PROPS[1:]]:
    base = p.replace(", beyond size", ""); val = (lambda r: r[base] - (fit[base][0] + fit[base][1] * math.log(r["buried surface"]))) if p.endswith("beyond size") else (lambda r: r[base]); rs = {}
    for pdb, v in rows.items():
        c = spearman([val(r) for r in v], [r["step"] for r in v])
        if c is not None: rs[pdb] = c
    neg = sum(c < -1e-12 for c in rs.values()); pos = sum(c > 1e-12 for c in rs.values()); med = sorted(rs.values())[len(rs) // 2]; ws = spearman([val(r) for r in allr], [r["buried surface"] for r in allr])
    res[p] = dict(negative=neg, positive=pos, sign_test_two_sided_p=sign(neg, pos), median_spearman=med, spearman_with_buried_surface_over_all_interfaces=ws, per_complex=rs)
    out(f"{p:34s} {neg:9d} {pos:9d} {sign(neg, pos):12.4f} {med:8.2f}   {ws:10.2f}")
json.dump(res, open(os.path.join(HERE, "early_interfaces_test.json"), "w"), indent=1); open(os.path.join(HERE, "early_interfaces_test.txt"), "w").write("\n".join(L) + "\n")
