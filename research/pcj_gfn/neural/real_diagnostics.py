"""The same predictors of transfer error, on the 25 real complexes rather than on synthetic networks."""
import json, math, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
from transfer_wl import published_recursive, complex_problems, synthetic_problems, distil, table_policy, evaluate, uniform_baseline
from diagnostics_at_scale import policy_scores, spearman, partial, perm_p

if __name__ == "__main__":
    rng = random.Random(7)
    Recursive = published_recursive()
    PR = complex_problems()
    names = sorted(PR)
    tv = {k: [] for k in names}; ent = {k: [] for k in names}; res = {k: [] for k in names}
    for s in (22, 23, 24):
        model, secs = distil(Recursive, synthetic_problems(s, 96), 3000, s)
        for k in names:
            P = PR[k]; pol = table_policy(model, P)
            tv[k].append(evaluate(pol, P, P.reach)["mean_tv"])
            e, r = policy_scores(pol, P); ent[k].append(e); res[k].append(r)
    D = json.load(open("transfer_distance.json"))["complexes"]
    rows = {k: dict(chains=PR[k].n_chains, states=len(PR[k].choice), mean_tv=float(np.mean(tv[k])),
                    policy_entropy=float(np.mean(ent[k])), flow_residual=float(np.mean(res[k])),
                    wl_distance=D[k]["nearest_distance"]) for k in names}
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    out("%-8s %7s %9s %12s %12s %10s" % ("complex", "chains", "mean TV", "entropy", "residual", "WL"))
    for k in names:
        r = rows[k]
        out("%-8s %7d %9.4f %12.3f %12.4f %10.3f" % (k, r["chains"], r["mean_tv"], r["policy_entropy"], r["flow_residual"], r["wl_distance"]))
    t = [rows[k]["mean_tv"] for k in names]; ch = [rows[k]["chains"] for k in names]; st = [rows[k]["states"] for k in names]
    out("\npredictor            rho   | chains   | states")
    for f in ("wl_distance", "policy_entropy", "flow_residual"):
        y = [rows[k][f] for k in names]
        r0, p0 = perm_p(lambda z: spearman(t, z), y, 20000, rng)
        out("%-16s %+8.3f (p=%.4f)  %+8.3f  %+8.3f" % (f, r0, p0, partial(t, y, ch), partial(t, y, st)))
    inr = [k for k in names if PR[k].n_chains >= 6]
    ti = [rows[k]["mean_tv"] for k in inr]; chi = [rows[k]["chains"] for k in inr]
    out("\nthe %d complexes of six or more chains" % len(inr))
    for f in ("wl_distance", "policy_entropy", "flow_residual"):
        y = [rows[k][f] for k in inr]
        r0, p0 = perm_p(lambda z: spearman(ti, z), y, 20000, rng)
        r1, p1 = perm_p(lambda z: partial(ti, z, chi), y, 20000, rng)
        out("%-16s %+8.3f (p=%.4f); with chains held fixed %+.3f (p=%.4f)" % (f, r0, p0, r1, p1))
    json.dump(rows, open("real_diagnostics.json", "w"), indent=1)
    open("real_diagnostics.txt", "w").write("\n".join(L) + "\n")
