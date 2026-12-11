"""How far above its training sizes can PCJ-WLGFN be read?  (companion to transfer_wl.py)

transfer_wl.py shows that the fixed Weisfeiler-Lehman features transfer to a complex the sampler never trained on, and that
the pool of real complexes, which stops at 12 subunits, does worse on the 16-subunit 7ARC than a pool that reaches 14.
This script turns that one comparison into a curve: the largest subcomplex in training is varied, everything else is held
fixed, and the sampler is read on networks of 12, 14 and 16 subunits that are in no pool, and on 7ARC.

The point is the regime the sampler exists for.  A complex beyond the exact calculation has no answer to compare with, so
the honest way to say how far the sampler can be trusted is to measure how the error grows with the gap between the sizes
trained on and the size asked about, while an exact answer is still affordable.

  python3 transfer_sizes.py [--max-subunits 8 10 12 14 16] [--graphs 48] [--steps 3000] [--seeds 22 23 24]
    -> transfer_sizes.json, transfer_sizes.txt
"""
import argparse, json, os, random, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common_v2 import released, Problem, arc_problem, evaluate, uniform_baseline
import transfer_wl as T

def eval_targets(seed, sizes, per_size):
    """Networks held out of every pool: a different generator seed, so none of them is a training network."""
    modular_graph, _ = released(); rng = random.Random(seed); out = {}
    for n in sizes:
        ps = []
        for i in range(per_size):
            adj, w, _ = modular_graph(n, rng, modular=(i % 2 == 0)); P = Problem(adj, w)
            if P.full in P.logZ and P.choice: P.reach = P.exact_reach(); ps.append(P)
        out[n] = ps
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-subunits", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    ap.add_argument("--min-subunits", type=int, default=6, help="the smallest training network; 6 is the published pool")
    ap.add_argument("--graphs", type=int, default=48); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--target-sizes", type=int, nargs="+", default=[12, 14, 16])
    ap.add_argument("--targets-per-size", type=int, default=3); ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    L = []; out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = T.published_recursive()

    t0 = time.time()
    TG = eval_targets(90210, a.target_sizes, a.targets_per_size)
    A = arc_problem()
    out("held-out targets: " + ", ".join("%d subunits x%d" % (n, len(ps)) for n, ps in TG.items())
        + "; and 7ARC (16 subunits, real), built in %.0f s" % (time.time() - t0))
    ref = {str(n): float(np.mean([uniform_baseline(P, P.reach)["mean_tv"] for P in ps])) for n, ps in TG.items()}
    ref["7ARC"] = uniform_baseline(A, A.reach)["mean_tv"]
    out("uniform choice, the policy with no network: " + ", ".join("%s %.3f" % (k, v) for k, v in ref.items()))

    res = {"uniform": ref, "steps": a.steps, "graphs": a.graphs, "seeds": a.seeds, "pools": {}}
    out("\nmean total variation against the exact split probabilities, by the largest network in training")
    out("%-14s %10s" % ("trained up to", "pool build") + "".join("%14s" % ("%d subunits" % n) for n in a.target_sizes) + "%14s" % "7ARC")
    for hi in a.max_subunits:
        rows = {str(n): [] for n in a.target_sizes}; rows["7ARC"] = []; build = 0.0
        for s in a.seeds:
            tb = time.time(); pool = T.synthetic_problems(s, a.graphs, a.min_subunits, hi); build += time.time() - tb
            model, _ = T.distil(Recursive, pool, a.steps, s)
            for n, ps in TG.items():
                rows[str(n)].append(float(np.mean([evaluate(T.table_policy(model, P), P, P.reach)["mean_tv"] for P in ps])))
            rows["7ARC"].append(evaluate(T.table_policy(model, A), A, A.reach)["mean_tv"])
        res["pools"][hi] = {"build_seconds": round(build / len(a.seeds), 1),
                            "networks": a.graphs, "mean_tv": {k: v for k, v in rows.items()}}
        out("%-14d %9.0f s" % (hi, build / len(a.seeds))
            + "".join("%14.3f" % np.mean(rows[str(n)]) for n in a.target_sizes) + "%14.3f" % np.mean(rows["7ARC"]))

    json.dump(res, open(os.path.join(a.outdir, "transfer_sizes.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "transfer_sizes.txt"), "w").write("\n".join(L) + "\n")
