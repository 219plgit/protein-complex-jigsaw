"""One sampler for many complexes: can PCJ-WLGFN be trained once and applied to a complex it has never seen?

The features of PCJ-WLGFN are fixed Weisfeiler-Lehman statistics of a subcomplex, so they do not depend on the complex,
on the number of its subunits or on their names; the same parameters can therefore be read on any interface network.
This script tests whether they transfer, with no training on the complex that is evaluated.

  log F(S) is regressed on the exact log Z(S) of the training complexes (the distillation of train_recursive.py), and the
  policy that results, split scored by log w(A,B) + log F(A) + log F(B), is then compared with the exact split
  probabilities of a complex that was not trained on.

Three settings are reported, all with the published `--ablate wl` network and no training on the evaluated complex:
  each complex left out   trained on the other real complexes with reported subcomplexes (interfaces and buried surfaces
                          from importance_weighted_test), evaluated on the one left out
  7ARC from the real set  trained on all those complexes (3 to 12 subunits), evaluated on the 16-subunit peripheral arm
  7ARC from synthetic     the same quantity for the synthetic training networks of train_recursive.py --mode distill
Uniform choice is the reference: a policy with no network at all.

  python3 transfer_wl.py [--steps 3000] [--seeds 22 23 24]  ->  transfer_wl.json, transfer_wl.txt
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
from common_v2 import Problem, Encoder, arc_problem, evaluate, uniform_baseline, nparams

def published_recursive():
    """The network of train_recursive.py, taken from its source so that this script cannot drift from the published model."""
    src = open(os.path.join(HERE, "train_recursive.py")).read()
    part = src[src.index("class Recursive(Encoder):"):src.index("class Table(nn.Module):")]
    ns = dict(Encoder=Encoder, nn=nn, torch=torch, np=np, math=math)
    exec(compile(part, "train_recursive.py:Recursive", "exec"), ns)
    return ns["Recursive"]

def complex_problems():
    """The interface networks of the complexes with reported subcomplexes, scored as 7ARC is: the standardised logarithm of
    the buried surface, clipped, so that a weight means the same thing in every complex."""
    import importance_weighted_test as W
    out = {}
    for name, c in sorted(W.cases.items()):
        chains = sorted({x["a"] for x in c["I"]} | {x["b"] for x in c["I"]}); idx = {ch: i for i, ch in enumerate(chains)}
        n = len(chains)
        if n < 3: continue
        vals = np.array([math.log1p(x["s"]) for x in c["I"]]); mean = vals.mean(); sd = max(vals.std(), 1.0)
        adj = np.zeros((n, n), dtype=np.float32); Wm = np.zeros((n, n), dtype=np.float32)
        for x in c["I"]:
            i, j = idx[x["a"]], idx[x["b"]]; adj[i, j] = adj[j, i] = 1
            v = float(np.clip((math.log1p(x["s"]) - mean) / sd, -1.5, 1.5)); Wm[i, j] = Wm[j, i] = v
        P = Problem(adj, Wm)
        if P.full not in P.logZ: continue             # the whole complex must be connected by its interfaces
        P.reach = P.exact_reach(); P.name = name; P.n_chains = n
        if P.choice: out[name] = P                    # a complex whose every state has one split has nothing to learn
    return out

def synthetic_problems(seed, graphs=96, lo=6, hi=14):
    """The training networks of train_recursive.py --mode distill: modular and non-modular graphs of 6 to 14 subunits.
    lo and hi bound the number of subunits; the defaults are the published pool."""
    from common_v2 import released
    modular_graph, _ = released(); rng = random.Random(seed); out = []
    for _ in range(graphs):
        n = rng.randint(lo, hi); adj, w, _ = modular_graph(n, rng, modular=rng.random() < 0.8); out.append(Problem(adj, w))
    return out

def distil(Recursive, problems, steps, seed, batch=64):
    """log F regressed on exact log Z over the subcomplexes of the training problems (the published distillation)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    Recursive.ablate = "wl"; Recursive.exact_base = 0; model = Recursive()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    by = []
    for P in problems:
        d = {}
        for m in P.states: d.setdefault(bin(m).count("1"), []).append(m)
        by.append(d)
    t0 = time.time()
    for step in range(steps):
        g = random.randrange(len(problems)); P = problems[g]
        ms = [random.choice(by[g][random.choice(list(by[g]))]) for _ in range(batch)]
        idx = torch.tensor(ms); k = P.bits[idx].sum(1)
        target = torch.tensor([P.logZ[m] for m in ms], dtype=torch.float32)
        loss = (((model.log_flow(P, idx) - target) / (k - 1)) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    model.eval()
    return model, round(time.time() - t0, 1)

def table_policy(model, P):
    """log F of every subcomplex computed once, as train_recursive.py does before evaluating."""
    class T(nn.Module):
        def __init__(self):
            super().__init__(); ms = torch.tensor(sorted(P.logZ)); self.t = torch.zeros(1 << P.n)
            with torch.no_grad(): self.t[ms] = model.log_flow(P, ms)
        def forward(self, P, m, a_idx, b_idx): return torch.from_numpy(P.states[m][2]) + self.t[a_idx] + self.t[b_idx]
    return T()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--synthetic-graphs", type=int, default=96, help="networks in the synthetic pool, as train_recursive.py uses")
    ap.add_argument("--loo-seeds", type=int, default=0, help="how many of the seeds to use for the leave-one-out part "
                    "(0 uses all of them); the transfer to 7ARC always uses every seed")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    L = []; out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()

    PR = complex_problems()
    out("%d complexes with a connected interface network and a choice of splits: %s"
        % (len(PR), ", ".join("%s(%d)" % (k, P.n_chains) for k, P in PR.items())))
    res = {"complexes": {k: P.n_chains for k, P in PR.items()}, "steps": a.steps, "seeds": a.seeds,
           "left_out_seeds": (a.seeds[:a.loo_seeds] if a.loo_seeds else a.seeds)}

    # each complex left out: trained on the others, evaluated on it
    out("\neach complex left out: mean total variation against the exact split probabilities (0.5 is a coin toss)")
    out("%-8s %7s %9s %9s %9s" % ("complex", "chains", "states", "left out", "uniform"))
    loo = {}
    for name, P in PR.items():
        others = [Q for k, Q in PR.items() if k != name]
        tvs = []
        for s in (a.seeds[:a.loo_seeds] if a.loo_seeds else a.seeds):
            model, _ = distil(Recursive, others, a.steps, s)
            tvs.append(evaluate(table_policy(model, P), P, P.reach)["mean_tv"])
        u = uniform_baseline(P, P.reach)["mean_tv"]
        loo[name] = {"chains": P.n_chains, "states": len(P.choice), "tv": tvs, "mean_tv": float(np.mean(tvs)), "uniform_tv": u}
        out("%-8s %7d %9d %9.3f %9.3f" % (name, P.n_chains, len(P.choice), np.mean(tvs), u))
    res["left_out"] = loo
    better = sum(1 for v in loo.values() if v["mean_tv"] < v["uniform_tv"])
    out("better than uniform choice in %d of %d complexes; mean %.3f against %.3f"
        % (better, len(loo), np.mean([v["mean_tv"] for v in loo.values()]), np.mean([v["uniform_tv"] for v in loo.values()])))

    # 7ARC, never trained on, from the real complexes and from the synthetic networks
    out("\n7ARC (16 subunits, 46 interfaces), no training on it")
    A = arc_problem()
    res["arc"] = {"uniform_tv": uniform_baseline(A, A.reach)["mean_tv"], "exact_logZ": A.logZ[A.full]}
    for label in ("real complexes", "synthetic networks", "real and synthetic"):
        rows = []
        for s in a.seeds:
            syn = synthetic_problems(s, a.synthetic_graphs) if label != "real complexes" else []
            pool = list(PR.values()) if label == "real complexes" else (syn if label == "synthetic networks" else list(PR.values()) + syn)
            model, secs = distil(Recursive, pool, a.steps, s)
            T = table_policy(model, A); r = evaluate(T, A, A.reach)
            rows.append({"seed": s, "mean_tv": r["mean_tv"], "tree_kl_nats": r["kl_trees_nats"],
                         "logZ_error": float(T.t[A.full]) - A.logZ[A.full], "train_seconds": secs,
                         "parameters_used": nparams(model.flow_wl)})
            rows[-1]["pool_networks"] = len(pool); rows[-1]["pool_max_subunits"] = max(Q.n for Q in pool)
            out("  trained on %-18s seed %d: mean TV %.4f, tree KL %.2f nats, log Z error %+.2f, %.0f s of training"
                % (label, s, r["mean_tv"], r["kl_trees_nats"], rows[-1]["logZ_error"], secs))
        res["arc"]["trained_on_" + label.replace(" ", "_")] = rows
    out("  uniform choice on 7ARC: mean TV %.3f" % res["arc"]["uniform_tv"])

    json.dump(res, open(os.path.join(a.outdir, "transfer_wl.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "transfer_wl.txt"), "w").write("\n".join(L) + "\n")
