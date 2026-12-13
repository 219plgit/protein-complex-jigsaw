"""Does the Weisfeiler-Lehman distance say more than the size and the density of the network?

For every complex and every training network we also compute a plain summary distance: the Euclidean
distance between the pairs (number of subunits, interfaces per subunit), each standardised over the pool.
The nearest training network is taken under each distance, and the two are compared on the complexes inside
the size range of the pool: their own associations with the error, and each one's association with the error
when the other is held fixed.

    python3 transfer_distance_summary.py [--json transfer_distance.json] [--permutations 20000]
"""
import argparse, json, math, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heldout"))
from transfer_wl import complex_problems, synthetic_problems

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
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def summary(P):
    """(subunits, interfaces per subunit) of an interface network."""
    n = int(P.n)
    edges = int(np.triu(P.adj, 1).sum())
    return np.array([n, edges / n], dtype=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="transfer_distance.json")
    ap.add_argument("--permutations", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    D = json.load(open(a.json))
    C = D["complexes"]
    rng = random.Random(a.seed)
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]

    pool = synthetic_problems(D["seeds"][0], D["graphs"])[: D["pool"]]
    S = np.array([summary(Q) for Q in pool])
    mu, sd = S.mean(0), np.maximum(S.std(0), 1e-9)
    Sz = (S - mu) / sd
    PR = complex_problems()

    lo, hi = min(D["pool_subunits"]), max(D["pool_subunits"])
    names = [k for k in sorted(C) if lo <= C[k]["chains"] <= hi]
    rows = {}
    for k in names:
        v = (summary(PR[k]) - mu) / sd
        d = np.sqrt(((Sz - v) ** 2).sum(1))
        rows[k] = dict(mean_tv=C[k]["mean_tv"], chains=C[k]["chains"], wl=C[k]["nearest_distance"],
                       summary=float(d.min()), summary_mean=float(d.mean()))
    tv = [rows[k]["mean_tv"] for k in names]
    wl = [rows[k]["wl"] for k in names]
    su = [rows[k]["summary"] for k in names]
    ch = [rows[k]["chains"] for k in names]

    out("the %d complexes inside the size range (%d to %d subunits)" % (len(names), lo, hi))
    out("%-8s %7s %10s %12s %10s" % ("complex", "chains", "mean TV", "WL nearest", "summary"))
    for k in names:
        out("%-8s %7d %10.4f %12.3f %10.3f"
            % (k, rows[k]["chains"], rows[k]["mean_tv"], rows[k]["wl"], rows[k]["summary"]))

    def perm_p(stat, y):
        obs = stat(y)
        idx = list(range(len(y)))
        ge = sum(1 for _ in range(a.permutations)
                 if abs(stat([y[i] for i in rng.sample(idx, len(idx))])) >= abs(obs) - 1e-12)
        return obs, (ge + 1) / (a.permutations + 1)

    r1, p1 = perm_p(lambda y: spearman(tv, y), wl)
    r2, p2 = perm_p(lambda y: spearman(tv, y), su)
    r3, p3 = perm_p(lambda y: partial(tv, y, su), wl)
    r4, p4 = perm_p(lambda y: partial(tv, y, wl), su)
    out("\nmean total variation against each distance, and against each with the other held fixed")
    out("  WL distance                      %+.3f (p=%.4f)" % (r1, p1))
    out("  summary distance (size, density) %+.3f (p=%.4f)" % (r2, p2))
    out("  WL with the summary held fixed   %+.3f (p=%.4f)" % (r3, p3))
    out("  summary with WL held fixed       %+.3f (p=%.4f)" % (r4, p4))
    out("  the two distances agree at Spearman %+.3f; WL against chains %+.3f, summary against chains %+.3f"
        % (spearman(wl, su), spearman(wl, ch), spearman(su, ch)))

    json.dump({"complexes": rows,
               "wl": dict(rho=r1, p=p1), "summary": dict(rho=r2, p=p2),
               "wl_given_summary": dict(rho=r3, p=p3), "summary_given_wl": dict(rho=r4, p=p4),
               "wl_vs_summary": spearman(wl, su)},
              open("transfer_distance_summary.json", "w"), indent=1)
    open("transfer_distance_summary.txt", "w").write("\n".join(L) + "\n")
