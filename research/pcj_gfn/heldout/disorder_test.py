"""If two subunits both have disordered regions, they may fold together.  Tested on the 25 complexes with reported subcomplexes
(disorder_features.json; cofold_features.json for the interlocked pairs).

Disorder of a chain: the share of its deposited residues that are missing from the structure, and the share predicted unfolded when
the chain is alone (FoldIndex).  Folding on binding at an interface: the share of the residues of a chain at the interface that lie
in segments predicted unfolded.  For a pair of chains the smaller of the two values is used, so that it is high only when both
chains have it.
Written before the calculation: interfaces between two chains that both have disordered regions close early, also beyond size; and
the interlocked pairs of cofold_test.py have more of it than the other interfaces.
Read-outs: the Spearman correlation of each measure with the closing step within each complex (negative = closes early, as
predicted), as it is and beyond size; and interlocked pairs against the others (median, Mann-Whitney test).

  python3 disorder_test.py   ->  disorder_test.json, disorder_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman, sign
from scipy.stats import mannwhitneyu
D = json.load(open(os.path.join(HERE, "disorder_features.json"))); CF = json.load(open(os.path.join(HERE, "cofold_features.json"))); P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in D[p]["interfaces"]}; g = {frozenset((x["a"], x["b"])): x for x in CF[p]}; c = D[p]["chains"]
    for x in W.cases[p]["I"]:
        k = frozenset((x["a"], x["b"])); q = f[k]; a, b = c[x["a"]], c[x["b"]]
        x["d"] = {"predicted unfolded, both chains": min(a["unfolded"], b["unfolded"]), "predicted unfolded, either chain": max(a["unfolded"], b["unfolded"]), "missing from the structure, both chains": min(a["missing"], b["missing"]),
                  "interface residues predicted unfolded, both chains": min(q["unfolded_a"], q["unfolded_b"]), "interface residues predicted unfolded, either chain": max(q["unfolded_a"], q["unfolded_b"]),
                  "interface residues predicted unfolded, all": (q["unfolded_a"] * q["interface_a"] + q["unfolded_b"] * q["interface_b"]) / max(1, q["interface_a"] + q["interface_b"])}
        x["lock"] = g[k]["pair_free"] == 0
allr = [x for p in P for x in W.cases[p]["I"]]; KEYS = list(allr[0]["d"])
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}; ch = [v for p in P for v in D[p]["chains"].values()]
    out(f"{len(ch)} chains: median share missing from the structure {st.median(v['missing'] for v in ch):.2f}, predicted unfolded {st.median(v['unfolded'] for v in ch):.2f}; chains with more than a fifth predicted unfolded: {sum(v['unfolded'] > 0.2 for v in ch)}")
    out(f"{len(allr)} interfaces: median share of interface residues predicted unfolded {st.median(x['d']['interface residues predicted unfolded, all'] for x in allr):.2f}; both chains above a fifth in {sum(x['d']['interface residues predicted unfolded, both chains'] > 0.2 for x in allr)} interfaces")
    out(f"\n{'measure':54s} | {'Spearman':>9s} {'early/late':>11s} {'p':>6s} | beyond size {'Spearman':>9s} {'early/late':>11s} {'p':>6s} | interlocked / others  {'p':>7s}")
    for k in KEYS:
        pts = [(math.log(x["s"]), x["d"][k]) for x in allr]; mx = sum(a for a, _ in pts) / len(pts); my = sum(b for _, b in pts) / len(pts); b1 = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts); r1 = []; r2 = []
        for p in P:
            I = W.cases[p]["I"]; a = spearman([x["d"][k] for x in I], [x["step"] for x in I]); b = spearman([x["d"][k] - (my + b1 * (math.log(x["s"]) - mx)) for x in I], [x["step"] for x in I]); r1 += [a] if a is not None else []; r2 += [b] if b is not None else []
        n = lambda r: (sum(v < -1e-12 for v in r), sum(v > 1e-12 for v in r)); lk = [x["d"][k] for x in allr if x["lock"]]; ot = [x["d"][k] for x in allr if not x["lock"]]; mp = float(mannwhitneyu(lk, ot, alternative="two-sided").pvalue)
        res[k] = dict(spearman=st.median(r1), early_late=n(r1), p=sign(*n(r1)), beyond_spearman=st.median(r2), beyond_early_late=n(r2), beyond_p=sign(*n(r2)), interlocked_median=st.median(lk), others_median=st.median(ot), mann_whitney_p=mp)
        out(f"{k:54s} | {st.median(r1):9.2f} {n(r1)[0]:5d}/{n(r1)[1]:<5d} {sign(*n(r1)):6.2f} | {'':11s} {st.median(r2):9.2f} {n(r2)[0]:5d}/{n(r2)[1]:<5d} {sign(*n(r2)):6.2f} | {st.median(lk):9.2f} / {st.median(ot):<8.2f} {mp:7.3f}")
    json.dump(res, open(os.path.join(HERE, "disorder_test.json"), "w"), indent=1); open(os.path.join(HERE, "disorder_test.txt"), "w").write("\n".join(L) + "\n")
