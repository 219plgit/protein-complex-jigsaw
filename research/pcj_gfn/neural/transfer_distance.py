"""Does the Weisfeiler-Lehman distance say in advance how well a distilled sampler will transfer?

A sampler is distilled on synthetic interface networks alone and then applied, without further training, to
every real complex of `transfer_wl.complex_problems()`.  For each complex we record the mean total variation
against the exact split probabilities, and the Weisfeiler-Lehman distance from that complex to the nearest
network of the training pool.  The two are then compared by rank correlation: a negative relation would mean
that the distance of the article, which was built to compare complexes, also predicts where the sampler can
be trusted.

    python3 -I transfer_distance.py --pool 32 --seeds 22 23 24 --depth 6
"""
import argparse, json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heldout"))

from transfer_wl import (published_recursive, complex_problems, synthetic_problems, distil, table_policy,
                         evaluate, uniform_baseline)
from pcjigsaw.analyse import Model, wl_distance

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



def model_of(P, name="X"):
    """A pcjigsaw Model for the interface network of a Problem, with its scores."""
    names = [f"{name}{i}" for i in range(P.n)]
    interfaces, scores = [], {}
    for i in range(P.n):
        for j in range(i + 1, P.n):
            if P.adj[i, j]:
                interfaces.append((names[i], names[j]))
                scores[frozenset((names[i], names[j]))] = float(math.exp(P.W[i, j]))
    return Model(names=names, interfaces=interfaces, scores=scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--pool", type=int, default=32, help="synthetic networks whose distance is measured")
    ap.add_argument("--graphs", type=int, default=96, help="synthetic networks used for training")
    ap.add_argument("--depth", type=int, default=6, help="levels of the Weisfeiler-Lehman distance")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()
    PR = complex_problems()
    out("%d complexes, trained on synthetic networks alone" % len(PR))

    # one distillation per seed on the synthetic pool, then every complex evaluated exactly
    tv = {k: [] for k in PR}
    for s in a.seeds:
        pool = synthetic_problems(s, a.graphs)
        model, secs = distil(Recursive, pool, a.steps, s)
        out("seed %d: %d networks, %.0f s of training" % (s, len(pool), secs))
        for k, P in PR.items():
            tv[k].append(evaluate(table_policy(model, P), P, P.reach)["mean_tv"])

    # the distance from each complex to every training network, with the size of each network, so that the
    # nearest can be taken over the whole pool or over the networks of the same size
    refQ = synthetic_problems(a.seeds[0], a.graphs)[: a.pool]
    ref = [model_of(Q, "S") for Q in refQ]
    pool_subunits = [int(Q.n) for Q in refQ]
    rows = {}
    for k, P in PR.items():
        M = model_of(P, "C")
        t0 = time.time()
        d = [wl_distance(M, R, depth=a.depth)["distance"] for R in ref]
        same = [x for x, ns in zip(d, pool_subunits) if ns == P.n_chains]
        band = [x for x, ns in zip(d, pool_subunits) if abs(ns - P.n_chains) <= 1]
        rows[k] = {"chains": P.n_chains, "states": len(P.choice), "mean_tv": float(np.mean(tv[k])),
                   "tv": tv[k], "uniform_tv": uniform_baseline(P, P.reach)["mean_tv"],
                   "nearest_distance": float(min(d)), "mean_distance": float(np.mean(d)),
                   "distances": [float(x) for x in d],
                   "networks_of_the_same_size": len(same),
                   "nearest_same_size": float(min(same)) if same else None,
                   "nearest_within_one": float(min(band)) if band else None,
                   "distance_seconds": round(time.time() - t0, 1)}
        out("%-8s %2d chains  mean TV %.3f (uniform %.3f)  nearest %.4f  mean %.4f"
            % (k, P.n_chains, rows[k]["mean_tv"], rows[k]["uniform_tv"], rows[k]["nearest_distance"],
               rows[k]["mean_distance"]))

    def spearman(x, y):
        rx, ry = rank(x), rank(y)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))

    names = sorted(rows)
    t = [rows[k]["mean_tv"] for k in names]
    for field in ("nearest_distance", "mean_distance", "chains", "states"):
        out("Spearman of mean TV with %-17s %+.3f" % (field + ":", spearman([rows[k][field] for k in names], t)))
    better = sum(1 for k in names if rows[k]["mean_tv"] < rows[k]["uniform_tv"])
    out("better than uniform choice in %d of %d complexes; mean %.3f against %.3f"
        % (better, len(names), np.mean(t), np.mean([rows[k]["uniform_tv"] for k in names])))

    json.dump({"steps": a.steps, "seeds": a.seeds, "graphs": a.graphs, "pool": a.pool, "depth": a.depth,
               "pool_subunits": pool_subunits, "complexes": rows},
              open(os.path.join(a.outdir, "transfer_distance.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "transfer_distance.txt"), "w").write("\n".join(L) + "\n")
