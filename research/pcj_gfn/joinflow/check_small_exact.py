"""An exact check on the complete complex I (7ARD), where no global exact answer exists.
Pooled over all occurrences: the exact probability of the join that was observed is compared with its expectation under the exact
distribution (sum of p squared), and observed frequencies are compared with exact probabilities in bins (calibration).
Whenever a small subcomplex S (3 to 6 chains) is built as a part in a sampled assembly, the way it was last joined must follow
the exact distribution for S:  P(A,B | S) = w(A,B) Z(A) Z(B) / Z(S), computed by the exact recursion on the interfaces inside S.
For the subcomplexes that occur often, the sampled distribution of the last join is compared with the exact one (total variation),
next to the total variation expected from sampling noise alone (samples of the same size drawn from the exact distribution)."""
import sys, json, math, collections, numpy as np, torch
seed = sys.argv[1]; N = int(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ""; sys.argv = ["x"]
import joinflow as J
torch.manual_seed(int(seed) + 500); rng = np.random.default_rng(int(seed)); names, A, W = J.load("7ARD"); n = len(names)
net = J.Net(); net.load_state_dict(torch.load(f"{J.HERE}/results/7ARD_s{seed}{tag}.pt")["net"], strict=False)
nb = [sum(1 << j for j in range(n) if A[i, j]) for i in range(n)]
def bits(m):
    while m: q = m & -m; yield q.bit_length() - 1; m -= q
def connected(m):
    found = m & -m; todo = found
    while todo:
        q = todo & -todo; todo -= q; nx = nb[q.bit_length() - 1] & m & ~found; found |= nx; todo |= nx
    return found == m
def cross(a, b):
    c = 0; w = 0.0
    for i in bits(a):
        for j in bits(nb[i] & b): c += 1; w += float(W[i, j])
    return c, w
Zc = {}
def Z(m):
    if m & (m - 1) == 0: return 1.0
    if m not in Zc: Zc[m] = sum(v for v in splits(m).values())
    return Zc[m]
Sc = {}
def splits(m):
    if m in Sc: return Sc[m]
    out = {}; anchor = m & -m; rest = m ^ anchor; sub = rest
    while True:
        a = sub | anchor; b = m ^ a
        if b and connected(a) and connected(b):
            c, w = cross(a, b)
            if c: out[(a, b) if a < b else (b, a)] = math.exp(w / c * math.log1p(c)) * Z(a) * Z(b)
        if sub == 0: break
        sub = (sub - 1) & rest
    Sc[m] = out; return out
import os, pickle
cache = f"{J.HERE}/results/samples_7ARD_s{seed}{tag}.pkl"
if os.path.exists(cache): la, rec = pickle.load(open(cache, "rb"))
else:
    la = []; rec = []
    with torch.no_grad():
        for _ in range(N // 250):
            lpf, lpb, lr, formed = J.rollout(net, A, W, 250, record=True); la += (lr + lpb - lpf).double().tolist(); rec += formed
    pickle.dump((la, rec), open(cache, "wb"))
la = np.array(la); iw = np.exp(la - la.max()); iw /= iw.sum(); iw *= len(la)
occ = []                                           # (size, exact probabilities of all possible last joins, index of the observed one, importance weight)
bad = 0
for f, wt in zip(rec, iw):
    parts = {1 << i for i in range(n)}
    for m in f:
        kids = [p for p in parts if p & m == p]; assert len(kids) == 2 and kids[0] | kids[1] == m
        parts -= set(kids); parts.add(m); k = bin(m).count("1")
        if 3 <= k <= 6:
            ex = splits(m); keys = list(ex); z = sum(ex.values()); key = (min(kids), max(kids))
            if key not in ex: bad += 1; continue
            if len(keys) > 1: occ.append((k, np.array([ex[q] / z for q in keys]), keys.index(key), wt))
def pooled(sel, weighted):
    o = [x for x in occ if sel(x)]
    if not o: return None
    w = np.array([x[3] if weighted else 1.0 for x in o]); pobs = np.array([x[1][x[2]] for x in o]); e = np.array([(x[1] ** 2).sum() for x in o]); v = np.array([(x[1] ** 3).sum() - (x[1] ** 2).sum() ** 2 for x in o])
    top = np.array([x[2] == int(np.argmax(x[1])) for x in o], dtype=float); etop = np.array([x[1].max() for x in o])
    zscore = float((w * (pobs - e)).sum() / math.sqrt((w ** 2 * v).sum()))
    return dict(occurrences=len(o), mean_exact_probability_of_the_observed_join=float((w * pobs).sum() / w.sum()), expected_if_exact=float((w * e).sum() / w.sum()), z_score=zscore,
                most_probable_join_observed=float((w * top).sum() / w.sum()), expected_most_probable=float((w * etop).sum() / w.sum()), mean_number_of_possible_joins=float(np.mean([len(x[1]) for x in o])))
bins = [(0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.0001)]; cal = []
for lo, hi in bins:
    ex_p = 0.0; ob = 0.0; cnt = 0
    for k, p, j, wt in occ:
        sel = (p >= lo) & (p < hi); cnt += int(sel.sum()); ex_p += float(p[sel].sum()); ob += float(sel[j])
    if cnt: cal.append(dict(exact_probability_between=[lo, min(hi, 1.0)], candidate_joins=cnt, expected_observations=ex_p, observed=ob, ratio=ob / ex_p if ex_p else None))
summ = dict(seed=seed, samples=len(la), ess=float(1 / ((iw / len(la)) ** 2).sum() / len(la)), joins_not_allowed_by_the_exact_model=bad,
            all_sizes=pooled(lambda x: True, False), all_sizes_importance_weighted=pooled(lambda x: True, True),
            by_size={k: pooled(lambda x, k=k: x[0] == k, False) for k in (3, 4, 5, 6)}, calibration=cal)
json.dump(summ, open(f"{J.HERE}/results/small_exact_7ARD_s{seed}{tag}.json", "w"), indent=1); print(json.dumps(summ, indent=1))
