"""Does the Weisfeiler-Lehman distance predict the error of a transferred sampler, on many instances, and
does it say more than the scores a model can compute about itself?

A sampler is distilled on the published pool of synthetic interface networks and applied, without further
training, to a large held-out set drawn with a different seed.  For every held-out network the exact split
probabilities give the error, and five quantities that need no exact answer are recorded as candidate
predictors of it:

  wl_distance        Weisfeiler-Lehman distance to the nearest training network
  summary_distance   Euclidean distance in (subunits, interfaces per subunit), standardised over the pool
  policy_entropy     mean entropy of the policy's split distribution over the states that offer a choice
  flow_residual      mean squared flow-matching residual of the distilled model on this network, which is
                     the model's own self-consistency and needs no teacher
  subunits, states   the two measures of how hard the task is

The rank correlation of each with the error is reported, and the correlation of the distance with the error
when each of the others is held fixed.

    python3 diagnostics_at_scale.py --held-out 200 --pool-sample 48
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))

from transfer_wl import published_recursive, synthetic_problems, distil, table_policy, evaluate, uniform_baseline
from transfer_distance import model_of
from pcjigsaw.analyse import wl_distance

def rank(v):
    """Ranks of ``v``, with tied values sharing the average of their ranks.

    This is the convention Spearman's coefficient is defined with.  Ordinal ranks, which an
    ``argsort`` of an ``argsort`` would give, break ties arbitrarily and change the coefficient
    whenever a variable repeats a value, as the number of subunits does.
    """
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    out = np.empty(len(v), float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


def partial(x, y, z):
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (rxy - rxz * ryz) / math.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))


def perm_p(stat, y, n, rng):
    obs = stat(y)
    idx = list(range(len(y)))
    ge = sum(1 for _ in range(n) if abs(stat([y[i] for i in rng.sample(idx, len(idx))])) >= abs(obs) - 1e-12)
    return obs, (ge + 1) / (n + 1)


def summary(P):
    n = int(P.n)
    return np.array([n, int(np.triu(P.adj, 1).sum()) / n], dtype=float)


def policy_scores(pol, P):
    """Mean entropy of the policy over states with a choice, and its mean squared flow-matching residual.
    Neither uses an exact answer."""
    ents, res = [], []
    with torch.no_grad():
        for m in P.choice:
            A, B, pot, _ = P.states[m]
            lp = torch.log_softmax(pol(P, m, torch.from_numpy(A), torch.from_numpy(B)).double(), 0)
            p = lp.exp()
            ents.append(float(-(p * lp).sum()))
            f = pol.t                                     # learned log F of every subcomplex
            r = float(f[m] - torch.logsumexp(torch.from_numpy(pot).double() + f[A].double() + f[B].double(), 0))
            res.append(r ** 2)
    return float(np.mean(ents)), float(np.mean(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--graphs", type=int, default=96, help="training pool, as published")
    ap.add_argument("--held-out", type=int, default=200)
    ap.add_argument("--held-out-seed", type=int, default=909)
    ap.add_argument("--pool-sample", type=int, default=48, help="training networks the distance is measured to")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--permutations", type=int, default=20000)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    rng = random.Random(7)
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]

    Recursive = published_recursive()
    pool = synthetic_problems(a.seeds[0], a.graphs)
    held = synthetic_problems(a.held_out_seed, a.held_out)
    held = [P for P in held if P.full in P.logZ and P.choice]
    for P in held:
        P.reach = P.exact_reach()
    out("%d held-out networks of %d to %d subunits; training pool of %d, with the distance measured to %d"
        % (len(held), min(P.n for P in held), max(P.n for P in held), len(pool), a.pool_sample))

    tv = [[] for _ in held]
    ent = [[] for _ in held]
    fres = [[] for _ in held]
    for s in a.seeds:
        model, secs = distil(Recursive, synthetic_problems(s, a.graphs), a.steps, s)
        out("seed %d: %.0f s of training" % (s, secs))
        for i, P in enumerate(held):
            pol = table_policy(model, P)
            tv[i].append(evaluate(pol, P, P.reach)["mean_tv"])
            e, r = policy_scores(pol, P)
            ent[i].append(e)
            fres[i].append(r)

    S = np.array([summary(Q) for Q in pool])
    mu, sd = S.mean(0), np.maximum(S.std(0), 1e-9)
    Sz = (S - mu) / sd
    ref = [model_of(Q, "S") for Q in pool[: a.pool_sample]]
    t0 = time.time()
    rows = []
    for i, P in enumerate(held):
        M = model_of(P, "H")
        d = [wl_distance(M, R, depth=a.depth)["distance"] for R in ref]
        v = (summary(P) - mu) / sd
        rows.append(dict(subunits=int(P.n), states=len(P.choice), mean_tv=float(np.mean(tv[i])), tv=tv[i],
                         uniform_tv=uniform_baseline(P, P.reach)["mean_tv"],
                         wl_distance=float(min(d)), summary_distance=float(np.sqrt(((Sz - v) ** 2).sum(1)).min()),
                         policy_entropy=float(np.mean(ent[i])), flow_residual=float(np.mean(fres[i]))))
    out("distances in %.0f s" % (time.time() - t0))

    t = [r["mean_tv"] for r in rows]
    out("\nerror over the %d held-out networks: mean %.4f, against %.4f for uniform choice; better in %d"
        % (len(rows), float(np.mean(t)), float(np.mean([r["uniform_tv"] for r in rows])),
           sum(1 for r in rows if r["mean_tv"] < r["uniform_tv"])))
    out("spread over the three seeds within a network: median %.4f"
        % float(np.median([max(r["tv"]) - min(r["tv"]) for r in rows])))

    FIELDS = ["wl_distance", "summary_distance", "policy_entropy", "flow_residual", "subunits", "states"]
    out("\nrank correlation with the error (the network is the unit)")
    stats = {}
    for f in FIELDS:
        r, p = perm_p(lambda y: spearman(t, y), [x[f] for x in rows], a.permutations, rng)
        stats[f] = dict(rho=r, p=p)
        out("  %-18s %+.3f (p=%.4f)" % (f, r, p))
    out("\nthe distance with each of the others held fixed")
    for f in FIELDS[1:]:
        r, p = perm_p(lambda y: partial(t, y, [x[f] for x in rows]), [x["wl_distance"] for x in rows],
                      a.permutations, rng)
        stats["wl_given_" + f] = dict(rho=r, p=p)
        out("  wl given %-12s %+.3f (p=%.4f)" % (f, r, p))
    out("\nand each of the others with the distance held fixed")
    for f in FIELDS[1:]:
        r, p = perm_p(lambda y: partial(t, y, [x["wl_distance"] for x in rows]), [x[f] for x in rows],
                      a.permutations, rng)
        stats[f + "_given_wl"] = dict(rho=r, p=p)
        out("  %-12s given wl %+.3f (p=%.4f)" % (f, r, p))

    # every predictor against the error with the size of the network held fixed, which is what separates a
    # measure of difficulty from a measure of error
    for z in ("subunits", "states"):
        out("\neach predictor with the number of %s held fixed" % z)
        for f in ("wl_distance", "summary_distance", "policy_entropy", "flow_residual"):
            r, p = perm_p(lambda y: partial(t, y, [x[z] for x in rows]), [x[f] for x in rows],
                          a.permutations, rng)
            stats["%s_given_%s" % (f, z)] = dict(rho=r, p=p)
            out("  %-18s %+.3f (p=%.4f)" % (f, r, p))

    out("\nwithin each group of equal size")
    groups = {}
    for i, r0 in enumerate(rows):
        groups.setdefault(r0["subunits"], []).append(i)
    within = {}
    for z in sorted(groups):
        mem = groups[z]
        if len(mem) < 3:
            continue
        g = {f: spearman([t[i] for i in mem], [rows[i][f] for i in mem])
             for f in ("wl_distance", "flow_residual")}
        within[z] = dict(n=len(mem), **g)
        out("  %2d subunits (n=%2d)  wl %+.2f   residual %+.2f"
            % (z, len(mem), g["wl_distance"], g["flow_residual"]))
    stats["within_equal_size"] = within

    json.dump(dict(held_out=len(rows), seeds=a.seeds, steps=a.steps, pool=len(pool),
                   pool_sample=a.pool_sample, stats=stats, rows=rows),
              open(os.path.join(a.outdir, "diagnostics_at_scale.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "diagnostics_at_scale.txt"), "w").write("\n".join(L) + "\n")
