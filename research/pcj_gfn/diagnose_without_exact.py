"""Two things a reviewer may ask about the neural policy on 7ARC.
(1) Why it fails at the full complex: where the exact probability sits, by size of the smaller part of the split.
(2) A check that needs no exact answer: importance weights R(x)/q(x) of trees sampled from the policy
    (effective sample size and the estimate of log Z), compared here with the exact log Z."""
import sys, math, pickle, json, random, time
import numpy as np
from hgt_numpy import load_checkpoint, Policy
R = sys.argv[1]; D = pickle.load(open("exact_7arc.pkl", "rb"))
adj = D["adj"].astype(float); W = D["W"].astype(float); conn = D["conn"]; logZ = D["logZ"]; EC = D["EC"]; EW = D["EW"]; count = D["count"]
n = 16; full = (1 << n) - 1
def splits(m):
    anchor = m & -m; rest = m ^ anchor; sub = rest; S = []; P = []
    while True:
        a = sub | anchor; b = m ^ a
        if b and conn[a] and conn[b]:
            c = EC[m] - EC[a] - EC[b]; w = EW[m] - EW[a] - EW[b]; S.append((a, b)); P.append((w / c) * math.log1p(c))
        if sub == 0: break
        sub = (sub - 1) & rest
    return S, np.array(P)
# (1) the full complex
S, P = splits(full); L = np.array([logZ[a] + logZ[b] for a, b in S]) + P; p = np.exp(L - logZ[full]); p /= p.sum()
small = np.array([min(bin(a).count("1"), bin(b).count("1")) for a, b in S])
pol = Policy(load_checkpoint(R + "/hgtflow/prototype_results_seed21.pt")); q = pol.probs(adj, W, full, S)
out = {"root_split_mass_by_smaller_part": {int(k): dict(splits=int((small == k).sum()), exact=float(p[small == k].sum()), uniform=float((small == k).mean()), HGT=float(q[small == k].sum())) for k in sorted(set(small))}}
lc = np.array([math.log(count[a]) + math.log(count[b]) for a, b in S])
out["corr_exact_logp_with_log_tree_counts_at_root"] = float(np.corrcoef(np.log(p), lc)[0, 1])
out["corr_HGT_logq_with_log_tree_counts_at_root"] = float(np.corrcoef(np.log(q), lc)[0, 1])
# (2) importance weights of sampled trees
cache = {}
def step(m, kind):
    key = (m, kind)
    if key not in cache:
        S, P = splits(m)
        pr = np.ones(len(S)) / len(S) if kind == "uniform" else pol.probs(adj, W, m, S)
        cache[key] = (S, P, pr)
    return cache[key]
def sample(kind, rng):
    todo = [full]; lq = 0.0; lr = 0.0
    while todo:
        m = todo.pop()
        if m & (m - 1) == 0: continue
        S, P, pr = step(m, kind); i = rng.choices(range(len(S)), weights=pr)[0]
        lq += math.log(pr[i]); lr += P[i]; todo += list(S[i])
    return lr - lq
for kind in ("uniform", "HGT_seed21"):
    rng = random.Random(1); t = time.time(); lw = np.array([sample(kind, rng) for _ in range(4000)])
    mx = lw.max(); w = np.exp(lw - mx); ess = float(w.sum() ** 2 / (w ** 2).sum()); lz = float(mx + math.log(w.mean()))
    out[kind] = dict(samples=len(lw), ESS=ess, logZ_estimate=lz, exact_logZ=logZ[full], logZ_error=lz - logZ[full], seconds=round(time.time() - t, 1))
json.dump(out, open("diagnose_without_exact.json", "w"), indent=1); print(json.dumps(out, indent=1))
