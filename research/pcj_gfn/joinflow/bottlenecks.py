"""Bottlenecks of the interface network, from weighted samples of 7ARC and 7ARD.
1 interfaces and chains that every pathway needs (bridges and cut chains of the interface network)
2 for every size, the best-supported subcomplex (an obligatory intermediate has support near 1)
3 the last join: sizes of the two parts
python bottlenecks.py -> results/bottlenecks.json"""
import sys, os, json, math, pickle, collections, numpy as np
sys.argv = ["x"]
import joinflow as J
out = {}
for prob in ("7ARC", "7ARD"):
    names, A, W = J.load(prob); A = np.asarray(A); n = len(names)
    def comps(skip_edge=None, skip_node=None):
        seen = set(); c = 0
        for s in range(n):
            if s in seen or s == skip_node: continue
            c += 1; st = [s]; seen.add(s)
            while st:
                u = st.pop()
                for v in range(n):
                    if A[u, v] > 0 and v not in seen and v != skip_node and skip_edge not in ((u, v), (v, u)): seen.add(v); st.append(v)
        return c
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] > 0]
    bridges = [f"{names[i]}-{names[j]}" for i, j in edges if comps(skip_edge=(i, j)) > 1]
    cuts = [names[v] for v in range(n) if comps(skip_node=v) > 1]
    res = dict(chains=n, interfaces=len(edges), bridge_interfaces=bridges, cut_chains=cuts, runs=[])
    for seed in ("22", "23"):
        cache = f"{J.HERE}/results/samples_{prob}_s{seed}.pkl"
        if not os.path.exists(cache): sys.exit("The sampled assemblies are not there yet: run  python join_orders.py  first (about four minutes); it samples them and stores them in results/.")
        la, rec = pickle.load(open(cache, "rb")); la = np.array(la); w = np.exp(la - la.max()); w /= w.sum()
        sup = collections.defaultdict(float); last = collections.defaultdict(float)
        for f, x in zip(rec, w):
            for m in f[:-1]: sup[m] += x
            parts = set()
            for m in f[:-1]: parts = {p for p in parts if p & m != p} | {m}
            sizes = sorted(bin(p).count("1") for p in parts); a = sizes[-1] if sizes else 1; last[min(a, n - a)] += x
        best = {}
        for m, x in sup.items():
            k = bin(m).count("1")
            if k not in best or x > best[k][0]: best[k] = (x, m)
        prof = {k: dict(support=round(best[k][0], 4), missing=[names[i] for i in range(n) if not (best[k][1] >> i) & 1] if k > n // 2 else None,
                        members=[names[i] for i in range(n) if (best[k][1] >> i) & 1] if k <= n // 2 else None) for k in sorted(best)}
        res["runs"].append(dict(seed=seed, ess=float(1 / (w ** 2).sum() / len(w)), best_by_size=prof, last_join_smaller_part={int(k): round(v, 4) for k, v in sorted(last.items())}))
    out[prob] = res
    print(prob, "bridges", bridges, "cut chains", cuts)
    for r in res["runs"]:
        print(" seed", r["seed"], "last join, size of the smaller part:", r["last_join_smaller_part"])
        print("  best support by size:", " ".join(f"{k}:{v['support']:.2f}" for k, v in r["best_by_size"].items()))
json.dump(out, open(f"{J.HERE}/results/bottlenecks.json", "w"), indent=1)
