"""How many orders of joins build the same assembly tree?  For a tree with n chains the number of orders is (n-1)! divided by the
product, over its subcomplexes, of (number of chains - 1).  Importance-weighted over sampled assemblies of 7ARC and 7ARD.
python join_orders.py -> results/join_orders.json"""
import sys, os, json, math, pickle, numpy as np, torch
sys.argv = ["x"]
import joinflow as J
out = {}
for prob, seeds in (("7ARC", ("22", "23")), ("7ARD", ("22", "23"))):
    names, A, W = J.load(prob); n = len(names); rows = []
    for seed in seeds:
        cache = f"{J.HERE}/results/samples_{prob}_s{seed}.pkl"
        if os.path.exists(cache): la, rec = pickle.load(open(cache, "rb"))
        else:
            torch.manual_seed(int(seed) + 500); net = J.Net(); net.load_state_dict(torch.load(f"{J.HERE}/results/{prob}_s{seed}.pt")["net"], strict=False); la = []; rec = []
            with torch.no_grad():
                for _ in range(32):
                    lpf, lpb, lr, formed = J.rollout(net, A, W, 250, record=True); la += (lr + lpb - lpf).double().tolist(); rec += formed
            pickle.dump((la, rec), open(cache, "wb"))
        la = np.array(la); w = np.exp(la - la.max()); w /= w.sum()
        lo = []; cher = []; par = []
        for f in rec:
            size = [bin(m).count("1") for m in f]; lo.append((math.lgamma(n) - sum(math.log(s - 1) for s in size)) / math.log(10)); cher.append(sum(1 for s in size if s == 2))
            parts = set(); mx = 0
            for m in f:
                parts = {p for p in parts if p & m != p} | {m}; mx = max(mx, len(parts))
            par.append(mx)
        lo = np.array(lo); cher = np.array(cher); par = np.array(par)
        rows.append(dict(seed=seed, samples=len(rec), ess=float(1 / (w ** 2).sum() / len(w)), mean_log10_orders=float((w * lo).sum()), log10_orders_10_90=[float(np.quantile(lo, .1)), float(np.quantile(lo, .9))],
                         share_single_order=float(w[lo < 1e-9].sum()), mean_pairs_of_single_chains=float((w * cher).sum()), mean_most_subcomplexes_at_once=float((w * par).sum())))
    out[prob] = dict(chains=n, log10_all_orders_of_n_minus_1_joins=math.lgamma(n) / math.log(10), runs=rows); print(prob, json.dumps(out[prob]))
json.dump(out, open(f"{J.HERE}/results/join_orders.json", "w"), indent=1)
