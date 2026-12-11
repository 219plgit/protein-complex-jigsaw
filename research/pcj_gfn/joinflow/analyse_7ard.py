"""Samples assemblies of the complete complex I (7ARD) from a trained join-direction GFlowNet and summarises them with importance weights."""
import sys, json, math, itertools, numpy as np, torch
seed = sys.argv[1]; N = int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ""; sys.argv = ["x"]
import joinflow as J
if tag.endswith("_time"): J.JOIN_WEIGHT = "time"
torch.manual_seed(int(seed) + 100); names, A, W = J.load("7ARD"); n = len(names); W = W * 0 if tag == "_equal" else W; net = J.Net(); net.load_state_dict(torch.load(f"{J.HERE}/results/7ARD_s{seed}{tag}.pt")["net"])
ix = lambda L: [names.index(x) for x in L]; bm = lambda L: sum(1 << i for i in L)
Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Q = ix(["ND7", "ND9", "PSST", "TYKY", "B13"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"])
arm = ix(["PSST", "ND9", "ND7", "24 kDa", "51 kDa", "75 kDa", "TYKY", "39 kDa", "18 kDa", "13 kDa", "B8", "SDAP2", "B13", "B14", "B17.2", "B14.5a"])
P = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"]); mem = [i for i in range(n) if i not in arm]
sets = dict(N_core=Ncore, Q_module=Q, Q_core=Qcore, V1_V2_S1=ix(["24 kDa", "51 kDa", "75 kDa"]), peripheral_arm=arm, membrane_arm=mem, N_core_plus_Q=Ncore + Q)
masks = {k: bm(v) for k, v in sets.items()}; full = (1 << n) - 1
la = []; rec = []
with torch.no_grad():
    for _ in range(N // 250):
        lpf, lpb, lr, formed = J.rollout(net, A, W, 250, record=True); la += (lr + lpb - lpf).double().tolist(); rec += formed
la = np.array(la); w = np.exp(la - la.max()); w /= w.sum()
out = dict(seed=seed, samples=len(la), logZ=float(np.log(np.mean(np.exp(la - la.max()))) + la.max()), ess=float(1 / (w ** 2).sum() / len(la)), kl=None)
out["kl"] = out["logZ"] - float(la.mean())
def lca(f, a, b):
    m = (1 << a) | (1 << b); return min(bin(x).count("1") for x in f if x & m == m)
stat = {k: 0.0 for k in masks}; unw = {k: 0 for k in masks}; topo = {"QP_then_N": 0.0, "NQ_then_P": 0.0, "NP_then_Q": 0.0}; utopo = dict.fromkeys(topo, 0.0)
last = {"single_chain": 0.0, "N_core_side_without_Q": 0.0}; lastsize = 0.0; armclade = 0.0; step_pos = {k: 0.0 for k in ("N_core", "Q_core", "P")}
trip = list(itertools.product(Ncore, Qcore, P))
for f, wi in zip(rec, w):
    S = set(f)
    for k, m in masks.items():
        if m in S: stat[k] += wi; unw[k] += 1
    a_, b_ = None, None
    prev = f[-2]; # last join: the full complex is f[-1]; its two children: find the largest proper formed part that is a child
    kids = [x for x in f[:-1] if not any((x & y == x) and x != y for y in f[:-1])]   # maximal proper parts
    big = max(kids, key=lambda x: bin(x).count("1")) if kids else 0
    if len(kids) == 2: c1, c2 = kids
    elif len(kids) == 1: c1, c2 = kids[0], full ^ kids[0]
    else: c1 = c2 = 0
    small = min(bin(c1).count("1"), bin(c2).count("1")); lastsize += wi * small
    if small == 1: last["single_chain"] += wi
    for c in (c1, c2):
        if c & masks["N_core"] == masks["N_core"] and c & masks["Q_core"] == 0: last["N_core_side_without_Q"] += wi
    t = dict.fromkeys(topo, 0)
    for a, q, p in trip:
        x, y, z = lca(f, q, p), lca(f, a, q), lca(f, a, p); mn = min(x, y, z)
        t["QP_then_N" if x == mn else "NQ_then_P" if y == mn else "NP_then_Q"] += 1
    for k in topo: topo[k] += wi * t[k] / len(trip); utopo[k] += t[k] / len(trip) / len(rec)
    # step at which each chain first joins anything
    first = {}
    for s, x in enumerate(f):
        pass
out.update(support=stat, support_unweighted={k: v / len(rec) for k, v in unw.items()}, order_of_three=topo, order_of_three_unweighted=utopo, last_join=last, last_join_mean_smaller_side=lastsize)
json.dump(out, open(f"{J.HERE}/results/analysis_7ARD_s{seed}{tag}.json", "w"), indent=1); print(json.dumps(out, indent=1))
