"""The statistics of the zero-shot transfer, with the complex as the unit of analysis.

Reads ``transfer_distance.json``.  Each complex contributes one number, the mean of the three seeds; the
spread over seeds is reported separately and is never pooled with the complexes.  Associations are rank
correlations over complexes.  Two permutation tests are run, both permuting the distances over complexes and
leaving the errors in place: the first on the rank correlation, the second on the rank correlation with the
number of chains partialled out, which is the test that accounts for chain count.  A third test permutes
within groups of equal chain count, so that no permutation can change the sizes a distance belongs to.

    python3 -I transfer_distance_stats.py [--json transfer_distance.json] [--permutations 20000]
"""
import argparse, json, math, random
import numpy as np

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
    """Rank correlation of x and y with z held fixed."""
    rxy, rxz, ryz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def permutation(stat, x, y, z, n, rng, within=None):
    obs = stat(x, y, z)
    idx = list(range(len(y)))
    ge = 0
    for _ in range(n):
        if within is None:
            p = rng.sample(idx, len(idx))
        else:                                   # shuffle only inside groups of equal chain count
            p = list(idx)
            groups = {}
            for i, g in enumerate(within):
                groups.setdefault(g, []).append(i)
            for g, members in groups.items():
                shuffled = rng.sample(members, len(members))
                for a, b in zip(members, shuffled):
                    p[a] = b
        if abs(stat(x, [y[i] for i in p], z)) >= abs(obs) - 1e-12:
            ge += 1
    return obs, (ge + 1) / (n + 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="transfer_distance.json")
    ap.add_argument("--permutations", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    D = json.load(open(a.json))
    C = D["complexes"]
    pool = D.get("pool_subunits", [])
    lo, hi = (min(pool), max(pool)) if pool else (6, 14)
    rng = random.Random(a.seed)
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]

    names = sorted(C)
    out("%d complexes; training pool of %d networks of %d to %d subunits; %d seeds"
        % (len(names), D["graphs"], lo, hi, len(D["seeds"])))
    out("the unit of analysis is the complex: one mean total variation per complex, the mean of its seeds")
    spread = [max(C[k]["tv"]) - min(C[k]["tv"]) for k in names]
    out("spread over seeds within a complex: median %.4f, largest %.4f (never pooled with the complexes)"
        % (float(np.median(spread)), float(max(spread))))

    tv = [C[k]["mean_tv"] for k in names]
    ch = [C[k]["chains"] for k in names]
    out("\nall %d complexes" % len(names))
    out("  mean TV %.4f against %.4f for uniform choice; better in %d of %d"
        % (float(np.mean(tv)), float(np.mean([C[k]["uniform_tv"] for k in names])),
           sum(1 for k in names if C[k]["mean_tv"] < C[k]["uniform_tv"]), len(names)))
    for f in ("chains", "states", "nearest_distance", "mean_distance"):
        out("  Spearman with %-18s %+.3f" % (f, spearman([C[k][f] for k in names], tv)))

    inr = [k for k in names if lo <= C[k]["chains"] <= hi]
    out("\nthe %d complexes inside the size range of the pool (%d to %d subunits): %s"
        % (len(inr), lo, hi, ", ".join("%s(%d)" % (k, C[k]["chains"]) for k in inr)))
    tvi = [C[k]["mean_tv"] for k in inr]
    chi = [C[k]["chains"] for k in inr]
    stats = {}
    for f in ("nearest_distance", "nearest_same_size", "nearest_within_one"):
        d = [C[k].get(f) for k in inr]
        if any(x is None for x in d):
            out("  %s: not available for every complex (%d of %d)"
                % (f, sum(x is not None for x in d), len(d)))
            continue
        r1, p1 = permutation(lambda x, y, z: spearman(x, y), tvi, d, chi, a.permutations, rng)
        r2, p2 = permutation(partial, tvi, d, chi, a.permutations, rng)
        r3, p3 = permutation(partial, tvi, d, chi, a.permutations, rng, within=chi)
        out("  %-18s Spearman %+.3f (p=%.4f); with chains held fixed %+.3f (p=%.4f); "
            "permuting within equal chain counts %+.3f (p=%.4f)" % (f, r1, p1, r2, p2, r3, p3))
        stats[f] = dict(rho=r1, p=p1)
        if f == "nearest_distance":           # the association the text reports
            stats["chains_fixed"] = dict(rho=r2, p=p2)
            stats["within"] = dict(rho=r3, p=p3)
    out("  networks of the same size available: %s"
        % ", ".join("%s:%d" % (k, C[k]["networks_of_the_same_size"]) for k in inr))

    json.dump({"in_range": inr, "lo": lo, "hi": hi, "permutations": a.permutations, **stats},
              open("transfer_distance_stats.json", "w"), indent=1)
    open("transfer_distance_stats.txt", "w").write("\n".join(L) + "\n")
