"""Are polar pairs (hydrogen bonds, bridges through water, charged groups) relevant to the order of assembly at some distance?

bond_range_test.py found no difference between early and late interfaces in N/O pairs within 3.5 A.  Here the pairs of each class of
atom are followed shell by shell (polar_range_features.json): direct hydrogen bonds (to 3.5 A), the range of a bridge through one water
molecule (about 4-6.5 A), and the longer range of the field of charged groups.  Carbon-carbon pairs are the comparison.
For each class and shell, on the 25 complexes: the count per A^2 of buried surface in early against late interfaces (ratio of medians
per complex; complexes above/below 1; Wilcoxon test on the logarithm; classes with a zero median in a complex leave that complex
out), the Spearman correlation of the count per A^2 with the closing step within each complex, and the share of the class among all
pairs of the shell, early against late.  Cumulative ranges for the polar class and for charged groups follow.

  python3 polar_range_test.py   ->  polar_range_test.json, polar_range_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman
from scipy.stats import wilcoxon
D = json.load(open(os.path.join(HERE, "polar_range_features.json"))); ED = D["edges"]; F = D["complexes"]; P = list(W.cases); NAMES = [f"{lo}-{hi}" for lo, hi in zip([0] + ED[:-1], ED)]
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
def stat(fn):
    ratio = []; rs = []
    for p in P:
        I = W.cases[p]["I"]; top = max(x["step"] for x in I); d = [fn(x) for x in I]; steps = [x["step"] for x in I]; A = [q for q, t in zip(d, steps) if t < top]; B = [q for q, t in zip(d, steps) if t == top]
        if A and B and st.median(A) > 0 and st.median(B) > 0: ratio.append(st.median(A) / st.median(B))
        c = spearman(d, steps); rs += [c] if c is not None else []
    rs.sort(); logs = [math.log(x) for x in ratio]; wp = float(wilcoxon(logs).pvalue) if len(ratio) > 5 and any(abs(v) > 1e-12 for v in logs) else float("nan")
    return dict(complexes=len(ratio), ratio=st.median(ratio) if ratio else float("nan"), up=sum(x > 1 for x in ratio), down=sum(x < 1 for x in ratio), wilcoxon_p=wp, spearman=rs[len(rs) // 2], negative=sum(c < 0 for c in rs), positive=sum(c > 0 for c in rs))
fmt = lambda s: f"{s['ratio']:6.2f} {s['up']:3d}/{s['down']:<3d} {s['wilcoxon_p']:6.3f} {s['spearman']:6.2f} {s['negative']:3d}/{s['positive']:<3d}"
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}
    out("count per A^2 of buried surface, early against late:  ratio  up/down  Wilcoxon p  Spearman with step  neg/pos"); out(f"{'shell (A)':>10s} | {'polar (N/O with N/O)':^36s} | {'carbon with carbon':^36s} | {'mixed':^36s} | {'polar share of the shell':^36s}")
    for k, name in enumerate(NAMES):
        row = {c: stat(lambda x, c=c: x["q"][c][k] / x["s"]) for c in ("polar", "carbon", "mixed")}; row["polar share"] = stat(lambda x: x["q"]["polar"][k] / max(1, x["q"]["polar"][k] + x["q"]["carbon"][k] + x["q"]["mixed"][k]))
        res[name] = row; out(f"{name:>10s} | " + " | ".join(fmt(row[c]) for c in row))
    out("\ncumulative ranges"); res["ranges"] = {}; idx = lambda hi: ED.index(hi) + 1
    for label, c, lo, hi in (("polar within 3.5 A (hydrogen bonds)", "polar", 0, 3.5), ("polar 3.5-5 A", "polar", 3.5, 5), ("polar 4-7 A (bridge through one water)", "polar", 4, 7), ("polar within 7 A", "polar", 0, 7), ("polar 7-12 A", "polar", 7, 12),
                             ("opposite charges within 4 A (salt bridges)", "opposite", 0, 4), ("opposite charges within 8 A", "opposite", 0, 8), ("opposite charges within 12 A", "opposite", 0, 12), ("like charges within 8 A", "like", 0, 8), ("like charges within 12 A", "like", 0, 12)):
        a = idx(lo) if lo else 0; b = idx(hi); s = stat(lambda x: sum(x["q"][c][a:b]) / x["s"]); res["ranges"][label] = s; out(f"  {label:44s} {fmt(s)}   ({s['complexes']} complexes)")
    s = stat(lambda x: (sum(x["q"]["opposite"][:idx(8)]) - sum(x["q"]["like"][:idx(8)])) / x["s"]); res["ranges"]["opposite minus like within 8 A"] = s; out(f"  {'opposite minus like charges within 8 A':44s} spearman {s['spearman']:.2f}  {s['negative']}/{s['positive']}")
    json.dump(res, open(os.path.join(HERE, "polar_range_test.json"), "w"), indent=1); open(os.path.join(HERE, "polar_range_test.txt"), "w").write("\n".join(L) + "\n")
