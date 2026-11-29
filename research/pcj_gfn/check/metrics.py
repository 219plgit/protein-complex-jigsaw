"""All measures of agreement with the exact calculation on 7ARC, for any policy (a function giving scores for the splits of a state)."""
import math, numpy as np, torch
def full_metrics(policy, P):
    order = sorted(P.states, key=lambda m: bin(m).count("1")); Q = {}
    with torch.no_grad():
        for m in order:
            A, B, _, _ = P.states[m]; Q[m] = torch.softmax(policy(P, m, torch.from_numpy(A), torch.from_numpy(B)).double(), 0).numpy()
    tv = {}; kl = 0.0; G = {}; res = {}
    for m in order:                                   # small to large: the chi-square recursion needs the parts first
        A, B, _, p = P.states[m]; p = p.astype(np.float64); q = np.maximum(Q[m], 1e-300)
        G[m] = float(np.sum(p ** 2 / q * np.array([G.get(x, 1.0) for x in A.tolist()]) * np.array([G.get(x, 1.0) for x in B.tolist()])))
        if len(A) > 1: tv[m] = 0.5 * float(np.abs(q - p).sum())
        kl += P.reach.get(m, 0.0) * float(np.sum(p * np.log(np.maximum(p, 1e-300) / q)))
    rq = {P.full: 1.0}                                # probability, under the policy, that each subcomplex appears as an intermediate
    for m in reversed(order):
        r = rq.get(m, 0.0)
        if r == 0.0: continue
        A, B, _, _ = P.states[m]
        for a, b, pr in zip(A.tolist(), B.tolist(), Q[m].tolist()):
            if a & (a - 1): rq[a] = rq.get(a, 0.0) + r * pr
            if b & (b - 1): rq[b] = rq.get(b, 0.0) + r * pr
    inter = [m for m in order if m != P.full]; e = np.array([abs(rq.get(m, 0.0) - P.reach.get(m, 0.0)) for m in inter]); ex = np.array([P.reach.get(m, 0.0) for m in inter]); mo = np.array([rq.get(m, 0.0) for m in inter])
    pair = np.array([bin(m).count("1") == 2 for m in inter]); w = np.array([P.reach.get(m, 0.0) for m in tv]); t = np.array(list(tv.values()))
    A, B, _, p = P.states[P.full]; small = np.minimum(P.bits[A].sum(1).numpy(), P.bits[B].sum(1).numpy())
    return dict(mean_tv=float(t.mean()), visit_weighted_tv=float((w * t).sum() / w.sum()), tv_full=tv[P.full], tree_kl=kl, ess_exact=1.0 / G[P.full], single_chain_mass=float(Q[P.full][small == 1].sum()),
                intermediate_max_err=float(e.max()), intermediate_mean_err=float(e.mean()), pair_max_err=float(e[pair].max()), pair_corr=float(np.corrcoef(ex[pair], mo[pair])[0, 1]),
                top20_overlap=len(set(np.argsort(-ex)[:20]) & set(np.argsort(-mo)[:20])), pairs={int(m): [float(P.reach.get(m, 0.0)), float(rq.get(m, 0.0))] for m in inter if bin(m).count("1") == 2})
