"""Three named GFlowNet objectives on the same model, the same networks and the same wall-clock budget.

The model is the published recursive policy with fixed Weisfeiler-Lehman features (PCJ-WLGFN).  Only the
training objective changes:

  fm   flow matching: at every visited subcomplex, log F(S) must equal the log-sum-exp over all its splits
       of log w(A,B) + log F(A) + log F(B)
  db   detailed balance along a sampled tree: at every decision, log F(S) + log P_F(A,B | S) must equal
       log w(A,B) + log F(A) + log F(B); the backward policy is deterministic, since a tree has one
       construction path, so log P_B is zero
  tb   trajectory balance: for a sampled tree, log Z + sum of log P_F must equal the log reward, the sum of
       the join weights, with log Z a single learned scalar

Each run is given the same number of seconds, and is scored by the mean total variation from the exact
split probabilities over every state that offers a choice.

    python3 objectives_matched.py --seconds 60 --networks 6 --seeds 22 23
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
sys.path.insert(0, os.path.join(HERE, "..", "sweep"))

from transfer_wl import published_recursive, synthetic_problems, table_policy, evaluate, uniform_baseline


def rollout(model, P, eps, rng):
    """One tree, top-down, with an epsilon of uniform exploration. Returns the decisions taken."""
    todo, dec = [P.full], []
    while todo:
        m = todo.pop()
        if m & (m - 1) == 0:
            continue
        A, B, pot, _ = P.states[m]
        lp = torch.log_softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0)
        with torch.no_grad():
            pr = (1 - eps) * lp.exp() + eps / len(A)
            i = int(torch.multinomial(pr, 1))
        dec.append((m, int(A[i]), int(B[i]), lp[i], float(pot[i])))
        todo += [int(A[i]), int(B[i])]
    return dec


def train(Recursive, P, objective, seconds, seed, batch=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    Recursive.ablate = "wl"
    model = Recursive()
    logZ = nn.Parameter(torch.zeros(()))
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])
    rng = random.Random(seed)
    t0 = time.time()
    steps = 0
    while time.time() - t0 < seconds:
        eps = max(0.0, 0.1 * (1 - (time.time() - t0) / (0.7 * seconds)))
        losses = []
        if objective == "fm":
            visited = set()
            with torch.no_grad():
                for _ in range(batch):
                    for m, x, y, _, _ in rollout(model, P, eps, rng):
                        visited.add(m)
            vis = sorted(visited)
            need = set(vis)
            for m in vis:
                need.update(P.states[m][0].tolist())
                need.update(P.states[m][1].tolist())
            need = torch.tensor(sorted(need))
            f = model.log_flow(P, need)
            pos = {int(m): i for i, m in enumerate(need.tolist())}
            for m in vis:
                A, B, pot, _ = P.states[m]
                ia = torch.tensor([pos[x] for x in A.tolist()])
                ib = torch.tensor([pos[x] for x in B.tolist()])
                losses.append(f[pos[m]] - torch.logsumexp(torch.from_numpy(pot) + f[ia] + f[ib], 0))
            loss = (torch.stack(losses) ** 2).mean()
        elif objective == "db":
            for _ in range(batch):
                dec = rollout(model, P, eps, rng)
                need = sorted({m for m, _, _, _, _ in dec} | {x for _, x, _, _, _ in dec}
                              | {y for _, _, y, _, _ in dec})
                f = model.log_flow(P, torch.tensor(need))
                pos = {int(m): i for i, m in enumerate(need)}
                for m, x, y, lp, pot in dec:
                    losses.append(f[pos[m]] + lp - pot - f[pos[x]] - f[pos[y]])
            loss = (torch.stack(losses) ** 2).mean()
        elif objective == "tb":
            for _ in range(batch):
                dec = rollout(model, P, eps, rng)
                lp = torch.stack([d[3] for d in dec]).sum()
                reward = sum(d[4] for d in dec)
                losses.append(logZ + lp - reward)
            loss = (torch.stack(losses) ** 2).mean()
        else:
            raise ValueError(objective)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + [logZ], 2.0)
        opt.step()
        steps += 1
    model.eval()
    return model, steps, float(logZ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--networks", type=int, default=6)
    ap.add_argument("--network-seed", type=int, default=515)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23])
    ap.add_argument("--objectives", nargs="+", default=["fm", "db", "tb"])
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()

    nets = [P for P in synthetic_problems(a.network_seed, a.networks * 3) if P.full in P.logZ and P.choice]
    nets = sorted(nets, key=lambda P: P.n)[: a.networks]
    for P in nets:
        P.reach = P.exact_reach()
    out("%d networks of %s subunits; %.0f s of training for each objective and seed"
        % (len(nets), ", ".join(str(int(P.n)) for P in nets), a.seconds))

    rows = []
    for i, P in enumerate(nets):
        u = uniform_baseline(P, P.reach)["mean_tv"]
        line = dict(network=i, subunits=int(P.n), states=len(P.choice), uniform_tv=u)
        for ob in a.objectives:
            tvs, st = [], []
            for s in a.seeds:
                model, steps, lz = train(Recursive, P, ob, a.seconds, s)
                tvs.append(evaluate(table_policy(model, P), P, P.reach)["mean_tv"])
                st.append(steps)
            line[ob] = dict(mean_tv=float(np.mean(tvs)), tv=tvs, steps=st)
        rows.append(line)
        out("  network %d (%2d subunits, %4d states): uniform %.3f; %s"
            % (i, P.n, len(P.choice), u,
               "; ".join("%s %.3f (%s steps)" % (ob, line[ob]["mean_tv"],
                                                 "/".join(str(x) for x in line[ob]["steps"]))
                         for ob in a.objectives)))

    out("\nmean over the %d networks" % len(rows))
    for ob in a.objectives:
        out("  %-3s %.4f   better than uniform in %d of %d"
            % (ob, float(np.mean([r[ob]["mean_tv"] for r in rows])),
               sum(1 for r in rows if r[ob]["mean_tv"] < r["uniform_tv"]), len(rows)))
    best = {}
    for r in rows:
        b = min(a.objectives, key=lambda ob: r[ob]["mean_tv"])
        best[b] = best.get(b, 0) + 1
    out("  best on each network: " + ", ".join("%s %d" % (k, v) for k, v in sorted(best.items())))

    json.dump(dict(seconds=a.seconds, seeds=a.seeds, rows=rows),
              open(os.path.join(a.outdir, "objectives_matched.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "objectives_matched.txt"), "w").write("\n".join(L) + "\n")
