"""Do the atom pairs at the distances of hydrogen bonds and van der Waals contacts say when an interface closes?

Expectation, written before the calculation: the pairs that hold an interface together are those within hydrogen-bond distance
(N/O with N/O within 3.5 A) and in van der Waals contact (other heavy-atom pairs within 4.5 A); interfaces that close early should
have more of them, also for a given buried surface.  On the 25 complexes with reported subcomplexes, for each class of pairs and each
shell of distance (bond_range_features.json):
(1) the count as it is: Spearman correlation with the closing step within each complex (negative = more pairs closes earlier);
(2) the count per A^2 of buried surface: early against late interfaces (ratio of medians per complex, sign and Wilcoxon tests), and
    the Spearman correlation with the closing step;
(3) pairs of interfaces of different closing steps that buried surface and the count put in opposite order: which is right;
(4) the count as the size of an interface for the three methods: reported subcomplexes recovered of 66.

  python3 bond_range_test.py   ->  bond_range_test.json, bond_range_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
from scipy.stats import wilcoxon
F = json.load(open(os.path.join(HERE, "bond_range_features.json"))); P = list(W.cases); SH = list(next(iter(F.values()))[0]["shells"])
KEYS = [("hydrogen-bond range (N/O, 3.5 A)", lambda q: q["hydrogen_bond_range"]), ("van der Waals contact (4.5 A)", lambda q: q["van_der_waals"]), ("carbon-carbon within 4.5 A", lambda q: q["carbon_carbon"]),
        ("both (all pairs within 4.5 A)", lambda q: q["hydrogen_bond_range"] + q["van_der_waals"])] + [(f"shell {s} A", (lambda s: lambda q: q["shells"][s])(s)) for s in SH]
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}
    out(f"{'pairs':34s} | {'count: Spearman':>16s} {'neg/pos':>8s} | {'per A^2: early/late':>20s} {'up/down':>8s} {'Wilcoxon p':>11s} {'Spearman':>9s} {'neg/pos':>8s} | {'disagreements: count/surface right':>35s} | " + " ".join(f"{m[:12]:>12s}" for m in W.METHODS))
    for name, fn in KEYS:
        r1 = []; r2 = []; ratio = []; c = s = 0
        for p in P:
            I = W.cases[p]["I"]; top = max(x["step"] for x in I); v = [fn(x["q"]) for x in I]; d = [fn(x["q"]) / x["s"] for x in I]; steps = [x["step"] for x in I]
            a = spearman(v, steps); b = spearman(d, steps); r1 += [a] if a is not None else []; r2 += [b] if b is not None else []
            A = [q for q, t in zip(d, steps) if t < top]; B = [q for q, t in zip(d, steps) if t == top]
            if A and B and st.median(A) > 0 and st.median(B) > 0: ratio.append(st.median(A) / st.median(B))
            for i in range(len(I)):
                for j in range(i + 1, len(I)):
                    if steps[i] == steps[j]: continue
                    ds = I[i]["s"] - I[j]["s"]; dp = v[i] - v[j]
                    if ds * dp >= 0: continue
                    if (steps[i] < steps[j]) == (dp > 0): c += 1
                    else: s += 1
        t = {m: 0.0 for m in W.METHODS}
        for p in P:
            cs = W.cases[p]; E = [(x["a"], x["b"], fn(x["q"]) + 1e-6) for x in cs["I"]]
            for m in W.METHODS: ts = CT.trees(m, cs["ch"], E); t[m] += sum(cs["score"](tr) for tr in ts) / len(ts)
        r1.sort(); r2.sort(); up = sum(x > 1 for x in ratio); dn = sum(x < 1 for x in ratio); wp = float(wilcoxon([math.log(x) for x in ratio]).pvalue)
        res[name] = dict(count_spearman_median=r1[len(r1) // 2], count_negative=sum(x < 0 for x in r1), count_positive=sum(x > 0 for x in r1), density_ratio_median=st.median(ratio), density_up=up, density_down=dn, density_wilcoxon_p=wp,
                         density_spearman_median=r2[len(r2) // 2], density_negative=sum(x < 0 for x in r2), density_positive=sum(x > 0 for x in r2), disagreements_count_right=c, disagreements_surface_right=s, recovered=t)
        out(f"{name:34s} | {r1[len(r1) // 2]:16.2f} {sum(x < 0 for x in r1):4d}/{sum(x > 0 for x in r1):<3d} | {st.median(ratio):20.3f} {up:4d}/{dn:<3d} {wp:11.3f} {r2[len(r2) // 2]:9.2f} {sum(x < 0 for x in r2):4d}/{sum(x > 0 for x in r2):<3d} | {c:20d} / {s:<12d} | " + " ".join(f"{t[m]:12.1f}" for m in W.METHODS))
    t = {m: 0.0 for m in W.METHODS}
    for p in P:
        cs = W.cases[p]; E = [(x["a"], x["b"], x["s"]) for x in cs["I"]]
        for m in W.METHODS: ts = CT.trees(m, cs["ch"], E); t[m] += sum(cs["score"](tr) for tr in ts) / len(ts)
    res["buried surface"] = dict(recovered=t); out(f"{'buried surface':34s} | {'':16s} {'':8s} | {'':20s} {'':8s} {'':11s} {'':9s} {'':8s} | {'':35s} | " + " ".join(f"{t[m]:12.1f}" for m in W.METHODS))
    json.dump(res, open(os.path.join(HERE, "bond_range_test.json"), "w"), indent=1); open(os.path.join(HERE, "bond_range_test.txt"), "w").write("\n".join(L) + "\n")
