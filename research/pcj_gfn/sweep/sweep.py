"""Which neural sampler works at which complexity? Synthetic interface networks of 8-16 subunits, three densities and two weight
spreads; every model is scored against the exact calculation at every state.

  python3 sweep.py --kind base|distilled|gfn|gfn_noenc|gfn_wl|tb --n 8..16 --dens 0.25|1|2 --beta 1|3 --g 0|1 [--minutes 15] [--seed 22]

base       uniform choice, and exact tree counts with the weights ignored (no network)
distilled  the saved distilled networks of ../neural/results_rerun (seeds 22-24), applied without retraining
gfn        PCJ-GFN trained as a GFlowNet on this network (flow matching), for --minutes
gfn_noenc  the same without the graph encoder
gfn_wl     the same with fixed Weisfeiler-Lehman features in place of the learned encoder
tb         pooled scorer trained by trajectory balance, for --minutes
"""
import sys, os, json, math, random, time, pickle, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.join(HERE, "..", "neural"); sys.path.insert(0, RR); sys.path.insert(0, os.path.join(HERE, "..", "check"))
import numpy as np, torch
from torch import nn
import common_v2; from common_v2 import Problem, Hierarchical, Flat, Encoder, nparams
from metrics import full_metrics
src = open(os.path.join(RR, "train_recursive.py")).read(); ns = dict(vars(common_v2)); ns.update(nn=nn, torch=torch)
exec(src[src.index("class Recursive(Encoder)"):src.index("Recursive.ablate = a.ablate")], ns); Recursive, Table = ns["Recursive"], ns["Table"]

def make_graph(n, dens, g):
    """Random connected interface network: a random spanning tree plus round(dens*n) further interfaces; scores N(0,1) clipped at 1.5."""
    rng = random.Random(1000 * n + 100 * int(round(4 * dens)) + g); adj = np.zeros((n, n), dtype=np.float32)
    for i in range(1, n): j = rng.randrange(i); adj[i, j] = adj[j, i] = 1
    free = [(i, j) for i in range(n) for j in range(i) if not adj[i, j]]; rng.shuffle(free)
    for i, j in free[:min(len(free), int(round(dens * n)))]: adj[i, j] = adj[j, i] = 1
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i):
            if adj[i, j]: W[i, j] = W[j, i] = max(-1.5, min(1.5, rng.gauss(0, 1)))
    return adj, W

def problem(n, dens, beta, g):
    os.makedirs(os.path.join(HERE, "problems"), exist_ok=True)
    f = os.path.join(HERE, "problems", f"n{n}_d{dens:g}_b{beta:g}_g{g}.pkl")
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    adj, W = make_graph(n, dens, g); P = Problem(adj, beta * W); P.reach = P.exact_reach(); pickle.dump(P, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); return P

def describe(P):
    e = int(P.adj.sum() / 2); return dict(n=P.n, interfaces=e, loops=e - P.n + 1, subcomplexes=len(P.logZ), states_with_choice=len(P.choice),
                                          splits=int(sum(len(P.states[m][0]) for m in P.choice)), max_splits=int(max(len(v[0]) for v in P.states.values())), exact_logZ=float(P.logZ[P.full]))
KEEP = ("mean_tv", "visit_weighted_tv", "tv_full", "tree_kl", "ess_exact", "pair_corr", "pair_max_err")
def score(policy, P): r = full_metrics(policy, P); return {k: r[k] for k in KEEP}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", required=True); ap.add_argument("--n", type=int, required=True); ap.add_argument("--dens", type=float, required=True)
    ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--g", type=int, default=0); ap.add_argument("--minutes", type=float, default=15); ap.add_argument("--seed", type=int, default=22); ap.add_argument("--outdir", default="results")
    a = ap.parse_args(); tag = f"{a.kind}_n{a.n}_d{a.dens:g}_b{a.beta:g}_g{a.g}"; os.makedirs(os.path.join(HERE, a.outdir), exist_ok=True); out_f = os.path.join(HERE, a.outdir, tag + ".json")
    if os.path.exists(out_f): sys.exit(0)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); t0 = time.time()
    P = problem(a.n, a.dens, a.beta, a.g); out = dict(kind=a.kind, dens=a.dens, beta=a.beta, g=a.g, problem=describe(P)); budget = 60 * a.minutes
    if a.kind == "base":
        P0 = Problem(P.adj, 0.0 * P.W); t = torch.zeros(1 << P.n)
        for m, v in P0.logZ.items(): t[m] = v
        out["uniform"] = score(lambda P, m, A, B: torch.zeros(len(A)), P); out["count_only"] = score(lambda P, m, A, B: t[A] + t[B], P)
        out["log_count"] = float(P0.logZ[P0.full])
    elif a.kind == "distilled":
        res = {}
        for name, mk in (("gfn", lambda: Recursive()), ("gfn_noenc", lambda: Recursive()), ("pooled", lambda: Hierarchical()), ("flat", lambda: Flat())):
            stem = {"gfn": "recursive_distill", "gfn_noenc": "recursive_distill_scalars", "pooled": "distill_hier_large", "flat": "distill_flat_large"}[name]
            for seed in (22, 23, 24):
                mdl = mk(); mdl.load_state_dict(torch.load(os.path.join(RR, "results_rerun", f"{stem}_{seed}.pt"))); mdl.eval()
                Recursive.ablate = "scalars" if name == "gfn_noenc" else "none"
                pol = Table(mdl, P) if name.startswith("gfn") else mdl
                res.setdefault(name, []).append(score(pol, P))
        Recursive.ablate = "none"; out["distilled"] = res
    else:
        steps = 0; hist = []
        if a.kind in ("gfn", "gfn_noenc", "gfn_wl"):
            Recursive.ablate = {"gfn_noenc": "scalars", "gfn_wl": "wl"}.get(a.kind, "none"); model = Recursive(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            while time.time() - t0 < budget:
                eps = max(0.0, 0.1 * (1 - (time.time() - t0) / (0.7 * budget))); visited = set()
                with torch.no_grad():
                    for _ in range(4):
                        todo = [P.full]
                        while todo:
                            m = todo.pop()
                            if m & (m - 1) == 0: continue
                            visited.add(m); A, B, pot, _ = P.states[m]
                            pr = (1 - eps) * torch.softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0) + eps / len(A); i = int(torch.multinomial(pr, 1)); todo += [int(A[i]), int(B[i])]
                vis = sorted(visited); need = set(vis)
                for m in vis: need.update(P.states[m][0].tolist()); need.update(P.states[m][1].tolist())
                need = torch.tensor(sorted(need)); f = model.log_flow(P, need); pos = {int(m): i for i, m in enumerate(need.tolist())}; res = []
                for m in vis:
                    A, B, pot, _ = P.states[m]; ia = torch.tensor([pos[x] for x in A.tolist()]); ib = torch.tensor([pos[x] for x in B.tolist()])
                    res.append(f[pos[m]] - torch.logsumexp(torch.from_numpy(pot) + f[ia] + f[ib], 0))
                loss = (torch.stack(res) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); steps += 1
                if steps % 50 == 0: hist.append((steps, float(loss.detach()), round(time.time() - t0)))
            model.eval(); pol = Table(model, P); out.update(trees=4 * steps, learned_logZ=float(pol.t[P.full]))
        elif a.kind == "tb":
            model = Hierarchical(); logZ = nn.Parameter(torch.zeros(())); opt = torch.optim.Adam([{"params": model.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])
            while time.time() - t0 < budget:
                eps = max(0.0, 0.1 * (1 - (time.time() - t0) / (0.7 * budget))); losses = []
                for _ in range(8):
                    todo = [P.full]; lps = []; pots = 0.0
                    while todo:
                        m = todo.pop()
                        if m & (m - 1) == 0: continue
                        A, B, pot, _ = P.states[m]; lp = torch.log_softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0)
                        with torch.no_grad(): i = int(torch.multinomial((1 - eps) * lp.exp() + eps / len(A), 1))
                        lps.append(lp[i]); pots += float(pot[i]); todo += [int(A[i]), int(B[i])]
                    losses.append((logZ + torch.stack(lps).sum() - pots) ** 2)
                loss = torch.stack(losses).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); steps += 1
                if steps % 100 == 0: hist.append((steps, float(loss.detach()), round(time.time() - t0)))
            model.eval(); pol = model; out.update(trees=8 * steps, learned_logZ=float(logZ))
        else: raise SystemExit("unknown kind")
        Recursive.ablate = {"gfn_noenc": "scalars", "gfn_wl": "wl"}.get(a.kind, "none")
        out.update(steps=steps, train_seconds=round(time.time() - t0, 1), minutes=a.minutes, seed=a.seed, parameters=nparams(model), history=hist[-5:], logZ_error=out["learned_logZ"] - P.logZ[P.full]); out["flow"] = score(pol, P)
    out["seconds"] = round(time.time() - t0, 1); json.dump(out, open(out_f, "w"), indent=1)
    show = out.get("flow") or out.get("count_only") or {k: round(float(np.mean([x["mean_tv"] for x in v])), 3) for k, v in out["distilled"].items()}
    print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in show.items()}, "| s", out["seconds"], flush=True)
