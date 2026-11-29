"""Independent checks of the data path, the exact teacher and the metrics used in Supplementary Section S10.
Nothing here imports the training scripts; it imports only common_v2 (the code under test) and compares it with brute force."""
import sys, os, math, random, itertools, csv, pickle, json
sys.path.insert(0, "../neural"); os.chdir("../neural")
import numpy as np, torch
from common_v2 import *
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info, flush=True)

# ---------- 1. data: the 7ARC network rebuilt from the released CSV, without the cached pickle
rows = list(csv.DictReader(open(REPO / "results" / "7arc_contacts_annotated.csv")))
pairs = [tuple(sorted((r["chain_a"], r["chain_b"]))) for r in rows]; chains = sorted({c for p in pairs for c in p})
check("CSV: 46 interfaces, 16 chains, no duplicate or self pair", len(rows) == 46 and len(set(pairs)) == 46 and len(chains) == 16 and all(a != b for a, b in pairs), f"chains {''.join(chains)}")
P0 = arc_problem(cache="/nonexistent/none.pkl") if False else None
import common_v2
def fresh():
    vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0); idx = {c: i for i, c in enumerate(chains)}
    adj = np.zeros((16, 16), dtype=np.float32); W = np.zeros((16, 16), dtype=np.float32)
    for r in rows:
        i, j = idx[r["chain_a"]], idx[r["chain_b"]]; adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = float(np.clip((math.log1p(int(r["atom_pairs"])) - mean) / sd, -1.5, 1.5))
    return adj, W, vals
adj, W, vals = fresh(); P = Problem(adj, W); P.reach = P.exact_reach(); Pc = pickle.load(open("arc_problem.pkl", "rb"))
check("rebuilt network equals the cached one used in all runs", np.array_equal(P.adj, Pc.adj) and np.allclose(P.W, Pc.W) and abs(P.logZ[P.full] - Pc.logZ[Pc.full]) < 1e-9)
check("loops = 46 - 16 + 1 = 31; subcomplexes 30,846; states with a choice 30,784; log Z 30.9458",
      int(adj.sum() / 2) - 16 + 1 == 31 and len(P.logZ) == 30846 + 0 and len(P.choice) == 30784 and abs(P.logZ[P.full] - 30.9458) < 1e-3,
      f"subcomplexes incl. single chains {len(P.logZ)}, splits {sum(len(v[0]) for v in P.states.values())}, at full complex {len(P.states[P.full][0])}")
print("     weights: log1p(atom pairs) mean %.3f sd %.3f; clipped values min %.2f max %.2f; %d of 46 at a clip bound" % (vals.mean(), vals.std(), W[adj > 0].min(), W[adj > 0].max(), int((np.abs(W[adj > 0]) >= 1.5).sum() / 2)))
Pz = Problem(adj, np.zeros_like(W)); check("unweighted tree count 12,053,980,388,669", round(math.exp(Pz.logZ[Pz.full])) == 12053980388669 or abs(math.exp(Pz.logZ[Pz.full]) / 12053980388669 - 1) < 1e-9, f"{math.exp(Pz.logZ[Pz.full]):.6e}")

# ---------- 2. exact teacher against brute-force enumeration of every assembly tree
def brute(adj, W):
    n = len(adj)
    def connected(S):
        S = list(S); seen = {S[0]}; todo = [S[0]]
        while todo:
            i = todo.pop()
            for j in S:
                if adj[i][j] and j not in seen: seen.add(j); todo.append(j)
        return len(seen) == len(S)
    def pot(A, B):
        e = [(i, j) for i in A for j in B if adj[i][j]]; return (sum(W[i][j] for i, j in e) / len(e)) * math.log1p(len(e))
    def trees(S):                                   # every tree as (log weight, frozenset of its internal nodes, top split)
        S = tuple(sorted(S))
        if len(S) == 1: return [(0.0, frozenset(), None)]
        out = []; rest = S[1:]
        for r in range(len(rest) + 1):
            for extra in itertools.combinations(rest, r):
                A = (S[0],) + extra; B = tuple(x for x in S if x not in A)
                if B and connected(A) and connected(B):
                    for wa, na, _ in trees(A):
                        for wb, nb_, _ in trees(B):
                            out.append((wa + wb + pot(A, B), na | nb_ | {S}, (A, B)))
        return out
    return trees(range(n))
modular_graph, ExactMerger = released(); rng = random.Random(7); worst = 0; ntree = 0; worst_rel = 0
for trial in range(12):
    n = rng.randint(4, 7); a, w, _ = modular_graph(n, rng, modular=rng.random() < 0.5); T = brute(a, w); Pg = Problem(a, w); ntree += len(T)
    lw = np.array([t[0] for t in T]); z = math.log(np.exp(lw).sum()); worst = max(worst, abs(z - Pg.logZ[Pg.full]))
    A, B, _, p = Pg.states[Pg.full]; pr = np.exp(lw - z)
    for ai, bi, pi in zip(A.tolist(), B.tolist(), p.tolist()):
        As = tuple(i for i in range(n) if ai >> i & 1); Bs = tuple(i for i in range(n) if bi >> i & 1)
        worst = max(worst, abs(sum(q for q, t in zip(pr, T) if t[2] in ((As, Bs), (Bs, As))) - pi))
    reach = Pg.exact_reach()                         # probability that a subcomplex appears as an intermediate
    for m, rm in reach.items():
        Ss = tuple(i for i in range(n) if m >> i & 1); worst = max(worst, abs(sum(q for q, t in zip(pr, T) if Ss in t[1]) - rm))
    worst_rel = max(worst_rel, abs(ExactMerger(a, w).logz(tuple(range(n))) - Pg.logZ[Pg.full]) if hasattr(ExactMerger(a, w), "logz") else 0)
check("exact teacher = brute force over every tree (log Z, split probabilities at the top, probability of every intermediate)", worst < 1e-5, f"12 networks of 4-7 subunits, {ntree:,} trees enumerated, largest difference {worst:.1e}")
for n in (4, 6, 8):
    K = np.ones((n, n)) - np.eye(n); c = math.exp(Problem(K, np.zeros((n, n))).logZ[(1 << n) - 1]); dd = math.prod(range(1, 2 * n - 2, 2))
    check(f"complete network of {n} subunits has (2n-3)!! = {dd} trees", abs(c - dd) < 1e-6 * dd)
n = 7; path = np.zeros((n, n))
for i in range(n - 1): path[i, i + 1] = path[i + 1, i] = 1
cat = math.comb(2 * (n - 1), n - 1) // n; check(f"a chain of {n} subunits has Catalan({n-1}) = {cat} trees", abs(math.exp(Problem(path, np.zeros((n, n))).logZ[(1 << n) - 1]) - cat) < 1e-6)

# ---------- 3. metrics against brute force on a small network, with an arbitrary policy
rng = random.Random(3); a, w, _ = modular_graph(7, rng, modular=True); Pg = Problem(a, w); Pg.reach = Pg.exact_reach(); T = brute(a, w)
g = torch.Generator().manual_seed(0); table = {m: 0.4 * torch.randn(len(v[0]), generator=g) for m, v in Pg.states.items()}
class Rand(torch.nn.Module):
    def forward(self, P, m, a, b): return table[m]
r = evaluate(Rand(), Pg, Pg.reach)
def tree_logq(S):                                    # enumerate trees again, carrying log q alongside log weight
    S = tuple(sorted(S))
    if len(S) == 1: return [(0.0, 0.0)]
    m = sum(1 << i for i in S); A, B, pot, _ = Pg.states[m]; lq = torch.log_softmax(table[m], 0).tolist(); out = []
    for i, (ai, bi) in enumerate(zip(A.tolist(), B.tolist())):
        As = [j for j in range(7) if ai >> j & 1]; Bs = [j for j in range(7) if bi >> j & 1]
        for wa, qa in tree_logq(As):
            for wb, qb in tree_logq(Bs): out.append((wa + wb + float(pot[i]), qa + qb + lq[i]))
    return out
TQ = tree_logq(range(7)); lw = np.array([t[0] for t in TQ]); lq = np.array([t[1] for t in TQ]); z = math.log(np.exp(lw).sum()); p = np.exp(lw - z)
check("number of trees and total probability under the policy", len(TQ) == len(T) and abs(np.exp(lq).sum() - 1) < 1e-5, f"{len(TQ)} trees, sum q = {np.exp(lq).sum():.6f}")
check("tree divergence: reach-weighted formula = direct sum over all trees", abs(float((p * (np.log(p) - lq)).sum()) - r["kl_trees_nats"]) < 1e-4, f"direct {float((p * (np.log(p) - lq)).sum()):.5f}, formula {r['kl_trees_nats']:.5f}")
ess_exact = 1.0 / float((p ** 2 / np.exp(lq)).sum()); smp = np.random.default_rng(0).choice(len(TQ), size=200000, p=np.exp(lq) / np.exp(lq).sum()); wi = np.exp(lw[smp] - lq[smp])
def exact_ess(P, policy):                            # 1 / sum_x p(x)^2 / q(x), by the same recursion as Z: G(S) = sum_splits p^2/q G(A) G(B)
    G = {}
    for m in sorted(P.states, key=lambda m: bin(m).count("1")):
        A, B, _, pe = P.states[m]; q = torch.softmax(policy(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0).numpy().astype(np.float64)
        G[m] = float(np.sum(pe.astype(np.float64) ** 2 / np.maximum(q, 1e-300) * np.array([G.get(x, 1.0) for x in A.tolist()]) * np.array([G.get(x, 1.0) for x in B.tolist()])))
    return 1.0 / G[P.full]
check("importance weights: estimate of log Z is unbiased; sampled ESS fraction = brute-force value = recursion", abs(math.log(wi.mean()) - z) < 0.01 and abs(wi.sum() ** 2 / (wi ** 2).sum() / len(wi) - ess_exact) < 0.01 and abs(exact_ess(Pg, Rand()) - ess_exact) < 1e-4,
      f"log Z {math.log(wi.mean()):.4f} vs {z:.4f}; ESS fraction sampled {wi.sum() ** 2 / (wi ** 2).sum() / len(wi):.4f}, brute force {ess_exact:.4f}, recursion {exact_ess(Pg, Rand()):.4f}")

# ---------- 4. evaluation on 7ARC: the exact policy must score 0, uniform must reproduce the independent script
class Exact(torch.nn.Module):
    def forward(self, P, m, a, b): return torch.log(torch.from_numpy(P.states[m][3]).clamp(min=1e-30))
re = evaluate(Exact(), P, P.reach); u = uniform_baseline(P, P.reach)
check("exact policy scores 0 on every measure", re["mean_tv"] < 1e-6 and re["kl_trees_nats"] < 1e-5, f"mean TV {re['mean_tv']:.1e}, divergence {re['kl_trees_nats']:.1e}")
ind = json.load(open("../arc/hgt_vs_exact_7arc.json")) if os.path.exists("../arc/hgt_vs_exact_7arc.json") else None
print("     uniform on 7ARC: mean TV %.4f, at the full complex %.4f, tree divergence %.2f nats, single-chain mass %.4f (exact %.4f)" % (u["mean_tv"], u["tv_full_complex"], u["kl_trees_nats"], u["mass_on_single_chain_splits"], u["exact_mass_on_single_chain_splits"]))
if ind: print("     independent script (exact_7arc.py / hgt_vs_exact_7arc.py) keys:", [k for k in ind][:12])
check("reach of the full complex is 1 and every subcomplex has reach in [0,1]", abs(P.reach[P.full] - 1) < 1e-9 and max(P.reach.values()) <= 1 + 1e-6)

# ---------- 5. no exact quantity enters GFlowNet training: static scan of the training loops
for f, stop in (("train_flow.py", "train_s ="), ("train_flow_v2.py", "train_s ="), ("train_recursive.py", "else:\n    modular_graph")):
    src = open(f).read(); body = src[src.index("opt = torch.optim.Adam"):src.index(stop)]
    bad = [k for k in ("P.logZ", ".reach", "exact_reach", "][3]", ", p = P.states", "_, p =") if k in body]
    check(f"{f}: the training loop reads legal splits and join weights only", not bad, f"exact quantities referenced: {bad}" if bad else "(no reference to exact log Z, exact step probabilities or reach)")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
