"""Is there a trust region for design: at one large size, does the description say which networks the
distilled sampler gets right?

The state-level test of wl_state_distance.py found that the Weisfeiler-Lehman distance predicts the error
of a distilled sampler only through the size of the subcomplex.  That answer is of no use when a complex is
being designed, because then the size is large by assumption and fixed by the design.  The question that
matters there is the one the earlier test could not answer, because above seven chains only one to three
real complexes contributed: with the number of subunits held fixed, does the distance separate the networks
the sampler can be trusted on from the ones it cannot?

Here the networks are generated rather than observed, which is the design setting itself: a proposed complex
is a table of intended interfaces.  Many networks are drawn at each of several sizes, the exact split
probabilities are computed for each, and the sampler distilled on the published pool of 6 to 14 subunits is
applied without further training.  Each network then has an error and a distance, and the correlation is
taken within each size, where the size can explain nothing.  The largest size is outside the training range,
so the run also says whether the sampler degrades beyond the networks it was distilled on.

    python3 -I design_trust_region.py --sizes 12 14 16 --networks 60 --seeds 22 23 24
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
try:                                                   # the installed package, or the source tree beside it
    import pcjigsaw                                    # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from common import Problem
from common_v2 import released
from transfer_wl import published_recursive, synthetic_problems, distil, table_policy
from transfer_distance import model_of
from wl_state_distance import features, rank, spearman, partial_spearman
from pcjigsaw.analyse import wl_distance


def test_networks(seed, size, count):
    """Fresh networks of one size from the published generator, half modular, none of them trained on.

    A generator rather than a list: the exact state space of a sixteen-subunit network is large, and
    holding sixty of them at once exhausts the memory of a small machine.
    """
    modular_graph, _ = released()
    rng = random.Random(seed)
    made = 0
    while made < count:
        modular = made % 2 == 0
        adj, w, _ = modular_graph(size, rng, modular=modular)
        P = Problem(adj, w)
        if P.full not in P.logZ or not P.choice:
            continue                                   # the network must be connected and offer a choice
        P.modular = modular
        made += 1
        yield P


def mean_error(policy, P, states):
    """Mean total variation from the exact split probabilities over a fixed sample of choice states."""
    tv = []
    for m in states:
        A, B, _, p = P.states[m]
        q = torch.softmax(policy(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0).numpy()
        tv.append(0.5 * float(np.abs(q - p).sum()))
    return float(np.mean(tv))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 14, 16])
    ap.add_argument("--networks", type=int, default=60, help="test networks at each size")
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--graphs", type=int, default=96, help="training networks, as published")
    ap.add_argument("--ref", type=int, default=24, help="training networks the published distance is taken to")
    ap.add_argument("--states", type=int, default=400, help="choice states sampled per test network")
    ap.add_argument("--test-seed", type=int, default=9001)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()

    out("training pool: %d networks of 6 to 14 subunits, %d distillation steps" % (a.graphs, a.steps))
    models, refs, trainz, mus, sds = [], [], [], [], []
    for s in a.seeds:
        pool = synthetic_problems(s, a.graphs)
        model, secs = distil(Recursive, pool, a.steps, s)
        models.append(model)
        if not refs:                                   # the published distance is taken to one pool
            refs.append([model_of(Q, "S") for Q in pool[: a.ref]])
        # the training pool in the 94 numbers the network reads, one vector per subcomplex
        rng = np.random.default_rng(s)
        tr = []
        for Q in pool:
            ms = sorted(Q.logZ)
            if len(ms) > 2000:
                ms = sorted(rng.choice(ms, 2000, replace=False).tolist())
            tr.append(features(Q, ms))
        tr = np.concatenate(tr, 0)
        mu, sd = tr.mean(0), np.maximum(tr.std(0), 1e-6)
        mus.append(mu); sds.append(sd); trainz.append(((tr - mu) / sd).astype(np.float32))
        out("seed %d: %.0f s of distillation, %d training subcomplexes" % (s, secs, len(tr)))

    rows = []
    for size in a.sizes:
        t0 = time.time()
        out("\n%d subunits: %d networks%s" % (size, a.networks, " (beyond the training range)" if size > 14 else ""))
        for i, P in enumerate(test_networks(a.test_seed + size, size, a.networks)):
            rng = random.Random(a.test_seed + size * 1000 + i)
            ms = sorted(P.choice)
            if len(ms) > a.states:
                ms = sorted(rng.sample(ms, a.states))
            err, dfeat, dwl, dwl_mean = [], [], [], []
            M = model_of(P, "T")
            for j in range(len(a.seeds)):
                err.append(mean_error(table_policy(models[j], P), P, ms))
                f = ((features(P, [P.full]) - mus[j]) / sds[j]).astype(np.float32)
                d = np.sqrt(np.maximum(((trainz[j] - f) ** 2).sum(1), 0.0))
                dfeat.append(float(d.min()))
                if j == 0:                            # the same for every seed, so computed once
                    ds = [wl_distance(M, R, depth=6)["distance"] for R in refs[0]]
                    dwl.append(float(min(ds))); dwl_mean.append(float(np.mean(ds)))
            e = P.tadj.sum().item() / 2
            del M
            rows.append({"size": size, "modular": bool(P.modular), "states": len(P.choice),
                         "sampled": len(ms), "error": float(np.mean(err)), "error_per_seed": err,
                         "nearest_feature": float(np.mean(dfeat)),
                         "nearest_wl": float(np.mean(dwl)), "mean_wl": float(np.mean(dwl_mean)),
                         "interfaces": int(e), "loops": int(e - size + 1)})
        out("   %.0f s" % (time.time() - t0))

    res = {"networks": len(rows)}
    out("")
    for size in a.sizes:
        g = [r for r in rows if r["size"] == size]
        e = np.array([r["error"] for r in g])
        res["size_%d" % size] = {"n": len(g), "mean_error": float(e.mean()), "sd_error": float(e.std())}
        out("%d subunits: mean error %.4f (sd %.4f) over %d networks" % (size, e.mean(), e.std(), len(g)))
    out("")
    out("within each size, Spearman of error with the distance (the size can explain nothing):")
    for size in a.sizes:
        g = [r for r in rows if r["size"] == size]
        e = np.array([r["error"] for r in g])
        d = {k: np.array([r[k] for r in g]) for k in ("nearest_wl", "mean_wl", "nearest_feature", "loops")}
        res["within_%d" % size] = {k: round(spearman(v, e), 3) for k, v in d.items()}
        res["within_%d" % size]["modular_gap"] = round(
            float(np.mean([r["error"] for r in g if r["modular"]]) -
                  np.mean([r["error"] for r in g if not r["modular"]])), 4)
        out("   %2d subunits  %s" % (size, res["within_%d" % size]))
    out("")
    big = [r for r in rows if r["size"] == max(a.sizes)]
    e = np.array([r["error"] for r in big]); d = np.array([r["nearest_wl"] for r in big])
    o = np.argsort(d)
    res["largest_risk_coverage"] = {q: round(float(e[o[: max(1, int(round(len(o) * q / 100.0)))]].mean()), 4)
                                    for q in (25, 50, 75, 100)}
    out("at %d subunits, error over the networks nearest the training pool: %s"
        % (max(a.sizes), res["largest_risk_coverage"]))

    json.dump({"sizes": a.sizes, "networks": a.networks, "seeds": a.seeds, "steps": a.steps,
               "graphs": a.graphs, "ref": a.ref, "states": a.states, "test_seed": a.test_seed,
               "summary": res, "rows": rows},
              open(os.path.join(a.outdir, "design_trust_region.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "design_trust_region.txt"), "w").write("\n".join(L) + "\n")
