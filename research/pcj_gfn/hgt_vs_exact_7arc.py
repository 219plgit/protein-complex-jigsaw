"""PCJ-HGTFlow against the exact calculation on the full 7ARC interface network: every state, every legal split."""
import sys, math, pickle, json, time
import numpy as np
from hgt_numpy import load_checkpoint, Policy
R = sys.argv[1]; D = pickle.load(open("exact_7arc.pkl", "rb"))
adj = D["adj"].astype(float); W = D["W"].astype(float); conn = D["conn"]; logZ = D["logZ"]; EC = D["EC"]; EW = D["EW"]; chains = D["chains"]; name = D["name"]
n = len(chains); full = (1 << n) - 1
models = {t or "_seed19": Policy(load_checkpoint(R + "/hgtflow/prototype_results" + t + ".pt")) for t in ["", "_seed20", "_seed21"]}
states = sorted((m for m in logZ if m & (m - 1)), key=lambda m: -bin(m).count("1"))
names = ["exact", "uniform", "local"] + ["HGT" + k for k in models]
reach = {k: {full: 1.0} for k in names}                     # probability that a subcomplex is a node of the tree
tv = {k: [] for k in names[1:]}; kl = {k: 0.0 for k in names[1:]}; size = []; nspl = []
cover = []                                                  # exact probability inside the 64-split shortlist rule (first half: largest cuts)
t0 = time.time()
for m in states:
    anchor = m & -m; rest = m ^ anchor; sub = rest; S = []; L = []; P = []
    while True:
        a = sub | anchor; b = m ^ a
        if b and conn[a] and conn[b]:
            c = EC[m] - EC[a] - EC[b]; w = EW[m] - EW[a] - EW[b]; pot = (w / c) * math.log1p(c)
            S.append((a, b)); L.append(logZ[a] + logZ[b] + pot); P.append(pot)
        if sub == 0: break
        sub = (sub - 1) & rest
    L = np.array(L); p = np.exp(L - logZ[m]); p /= p.sum()
    q = {"exact": p, "uniform": np.ones(len(S)) / len(S)}
    x = np.array(P); x = np.exp(x - x.max()); q["local"] = x / x.sum()
    if len(S) > 1:
        for k, mod in models.items(): q["HGT" + k] = mod.probs(adj, W, m, S)
        size.append(bin(m).count("1")); nspl.append(len(S))
        for k in names[1:]: tv[k].append(0.5 * np.abs(q[k] - p).sum())
    else:
        for k in models: q["HGT" + k] = np.ones(1)
    rm = reach["exact"].get(m, 0.0)
    for k in names:
        r = reach[k].get(m, 0.0)
        if r == 0.0: continue
        if k != "exact" and len(S) > 1 and rm > 0:
            kl[k] += rm * float(np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(q[k], 1e-300))))
        d = reach[k]
        for (a, b), pr in zip(S, q[k]):
            v = r * float(pr)
            if a & (a - 1): d[a] = d.get(a, 0.0) + v
            if b & (b - 1): d[b] = d.get(b, 0.0) + v
print("seconds", round(time.time() - t0, 1), "states with a choice", len(size), "legal splits in all", int(sum(nspl)))
size = np.array(size); nspl = np.array(nspl); out = {"states": int(len(size)), "legal_splits": int(nspl.sum())}
for k in names[1:]:
    t = np.array(tv[k])
    out[k] = dict(mean_TV=float(t.mean()), TV_at_full_complex=float(t[0]), mean_TV_by_size={int(s): float(t[size == s].mean()) for s in sorted(set(size))},
                  KL_trees_nats=kl[k])
# supports of subcomplexes: exact against each policy
ex = reach["exact"]; keys = [m for m in ex if m != full]
E = np.array([ex[m] for m in keys])
for k in names[1:]:
    Q = np.array([reach[k].get(m, 0.0) for m in keys])
    out[k]["support_max_abs_error"] = float(np.abs(Q - E).max()); out[k]["support_mean_abs_error"] = float(np.abs(Q - E).mean())
    out[k]["support_pearson"] = float(np.corrcoef(Q, E)[0, 1])
    top = np.argsort(-E)[:20]; out[k]["top20_overlap"] = int(len(set(top) & set(np.argsort(-Q)[:20])))
lab = lambda m: "+".join(name[chains[i]] for i in range(n) if (m >> i) & 1)
top = sorted(keys, key=lambda m: -ex[m])[:12]
out["top_exact_subcomplexes"] = [dict(subcomplex=lab(m), size=bin(m).count("1"), exact=round(ex[m], 4), **{k: round(reach[k].get(m, 0.0), 4) for k in names[1:]}) for m in top]
json.dump(out, open("hgt_vs_exact_7arc.json", "w"), indent=1)
for k in names[1:]:
    o = out[k]; print(k, "mean TV", round(o["mean_TV"], 4), "| TV at full complex", round(o["TV_at_full_complex"], 4), "| KL(trees) nats", round(o["KL_trees_nats"], 3),
                      "| support: max err", round(o["support_max_abs_error"], 3), "r", round(o["support_pearson"], 3), "top20", o["top20_overlap"])
print("mean TV by subcomplex size (HGT_seed19 / uniform):")
for s in sorted(out["HGT_seed19"]["mean_TV_by_size"]): print(" ", s, round(out["HGT_seed19"]["mean_TV_by_size"][s], 3), round(out["uniform"]["mean_TV_by_size"][s], 3), "n=", int((size == s).sum()))
for r in out["top_exact_subcomplexes"]: print(r)
