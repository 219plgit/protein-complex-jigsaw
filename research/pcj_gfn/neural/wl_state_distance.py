"""Does the Weisfeiler-Lehman description say, state by state, where a distilled sampler can be trusted?

The distance reported in the article compares whole complexes, and over 25 complexes it is largely a
statement about how many chains they have.  Here the same kind of description is applied to the states
themselves.  For every subcomplex at which the sampler has a choice, we take the 94 numbers the network
actually reads -- four scalars and the fixed Weisfeiler-Lehman refinement -- and measure the distance to the
nearest subcomplex of the pool the sampler was distilled on.  Against that we put the error at that state,
the total variation from the exact split probabilities.

Two things make this a fairer question than the one asked over complexes.  There are 2,063 states instead of
25 complexes, and the number of chains in the subcomplex can be held fixed, which is the state-level form of
the confound that explained most of the earlier correlation.  The script therefore reports the correlation
within each complex and within each subcomplex size as well as over all states, and ends with what the
distance buys in practice: the error over the states nearest the training pool against the error over the
farthest, and the whole risk-coverage curve between them.

    python3 -I wl_state_distance.py --steps 3000 --seeds 22 23 24
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heldout"))

from transfer_wl import published_recursive, complex_problems, synthetic_problems, distil


def rank(v):
    """Ranks of ``v``, with tied values sharing the average of their ranks."""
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
    rx, ry = rank(x) - rank(x).mean(), rank(y) - rank(y).mean()
    d = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def partial_spearman(x, y, z):
    """Spearman of x and y with the rank of z taken out of both by least squares."""
    rx, ry, rz = rank(x), rank(y), rank(z)
    rz = rz - rz.mean()
    if float((rz * rz).sum()) == 0:
        return spearman(x, y)
    res = lambda r: r - r.mean() - rz * float(((r - r.mean()) * rz).sum()) / float((rz * rz).sum())
    a, b = res(rx), res(ry)
    d = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


_R = []          # the published Recursive, compiled from source once


def features(P, ms):
    """The 94 numbers the Weisfeiler-Lehman network reads for each subcomplex of ``ms``.

    Taken from Recursive.log_flow of train_recursive.py so that this cannot drift from the published model:
    the four scalars, then wl_features with the same arguments.
    """
    R = _R[0] if _R else _R.append(published_recursive()) or _R[0]
    out = []
    for i in range(0, len(ms), 2048):
        idx = torch.tensor(ms[i:i + 2048])
        M = P.bits[idx]; k = M.sum(1); pair = M[:, :, None] * M[:, None, :]; A = P.tadj[None] * pair
        deg = A.sum(-1); e = deg.sum(1) / 2; strength = (A * P.tW[None]).sum(-1)
        sc = torch.stack([torch.log(k), e / k, (e - k + 1) / k,
                          (A * P.tW[None]).sum((1, 2)) / (2 * e.clamp(min=1))], 1)
        wl = R.wl_features(A, A * P.tW[None], M, deg, strength, k)
        out.append(torch.cat([sc, wl], 1).detach().numpy().astype(np.float32))
    return np.concatenate(out, 0)


def per_state_tv(policy, P):
    """Total variation from the exact split probabilities at every state where there is a choice."""
    tv, chains = [], []
    for m in sorted(P.choice):          # one canonical order, the same the features are taken in
        A, B, _, p = P.states[m]
        q = torch.softmax(policy(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0).numpy()
        tv.append(0.5 * float(np.abs(q - p).sum())); chains.append(int(bin(m).count("1")))
    return np.array(tv), np.array(chains)


def nearest(query, train, chunk=4096):
    """Distance from each row of ``query`` to the nearest row of ``train``, both already standardised."""
    tn = (train * train).sum(1)
    out = np.empty(len(query), np.float64)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk]
        d = (q * q).sum(1)[:, None] + tn[None, :] - 2.0 * (q @ train.T)
        out[i:i + chunk] = np.sqrt(np.maximum(d.min(1), 0.0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--graphs", type=int, default=96)
    ap.add_argument("--train-cap", type=int, default=120000, help="training subcomplexes kept, sampled evenly")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()
    PR = complex_problems()
    out("%d complexes, %d states with a choice" % (len(PR), sum(len(P.choice) for P in PR.values())))

    from transfer_wl import table_policy
    per_seed = []
    for s in a.seeds:
        t0 = time.time()
        pool = synthetic_problems(s, a.graphs)
        model, secs = distil(Recursive, pool, a.steps, s)

        # the training set in feature space: the subcomplexes log F was regressed on
        rng = np.random.default_rng(s)
        train, train_k = [], []
        for Q in pool:
            ms = sorted(Q.logZ)
            if len(ms) > 4000:
                ms = sorted(rng.choice(ms, 4000, replace=False).tolist())
            train.append(features(Q, ms))
            train_k.append(np.array([bin(m).count("1") for m in ms]))
        train = np.concatenate(train, 0); train_k = np.concatenate(train_k, 0)
        if len(train) > a.train_cap:
            keep = rng.choice(len(train), a.train_cap, replace=False)
            train, train_k = train[keep], train_k[keep]
        mu, sd = train.mean(0), np.maximum(train.std(0), 1e-6)
        trainz = ((train - mu) / sd).astype(np.float32)
        out("seed %d: %d training subcomplexes, %.0f s of distillation" % (s, len(train), secs))

        # the same training set split by the number of chains, so that a distance can be measured against
        # subcomplexes of the same size only: such a distance cannot stand in for the size itself
        ktrain = train_k
        by_size = {int(k): trainz[ktrain == k] for k in sorted(set(ktrain.tolist()))}

        rows = {}
        for name, P in sorted(PR.items()):
            tv, chains = per_state_tv(table_policy(model, P), P)
            ms = sorted(P.choice)
            assert chains.tolist() == [bin(m).count("1") for m in ms], "states out of order"
            f = ((features(P, ms) - mu) / sd).astype(np.float32)
            d = nearest(f, trainz)
            same = np.full(len(f), np.nan)
            for k in sorted(set(chains.tolist())):
                sel = chains == k
                if int(k) in by_size and len(by_size[int(k)]) >= 10:
                    same[sel] = nearest(f[sel], by_size[int(k)])
            rows[name] = {"tv": tv.tolist(), "distance": d.tolist(), "same_size": same.tolist(),
                          "chains_in_state": chains.tolist(), "complex_chains": int(P.n_chains)}
        per_seed.append(rows)
        out("   %.0f s in all" % (time.time() - t0))

    # the three seeds averaged state by state
    names = sorted(PR)
    tv = np.concatenate([np.mean([per_seed[i][n]["tv"] for i in range(len(a.seeds))], 0) for n in names])
    dist = np.concatenate([np.mean([per_seed[i][n]["distance"] for i in range(len(a.seeds))], 0) for n in names])
    same = np.concatenate([np.mean([per_seed[i][n]["same_size"] for i in range(len(a.seeds))], 0) for n in names])
    ksub = np.concatenate([np.array(per_seed[0][n]["chains_in_state"]) for n in names])
    which = np.concatenate([[n] * len(per_seed[0][n]["tv"]) for n in names])
    kcomp = np.concatenate([[per_seed[0][n]["complex_chains"]] * len(per_seed[0][n]["tv"]) for n in names])

    res = {"states": int(len(tv)), "complexes": len(names)}
    out("")
    out("%d states in all" % len(tv))
    res["spearman_all_states"] = spearman(dist, tv)
    res["spearman_given_subcomplex_size"] = partial_spearman(dist, tv, ksub)
    res["spearman_given_complex_size"] = partial_spearman(dist, tv, kcomp)
    out("Spearman of distance with error, over all states      %+.3f" % res["spearman_all_states"])
    out("   with the size of the subcomplex held fixed         %+.3f" % res["spearman_given_subcomplex_size"])
    out("   with the size of the complex held fixed            %+.3f" % res["spearman_given_complex_size"])

    # the same distance measured against training subcomplexes of the same number of chains only
    ok = ~np.isnan(same)
    res["same_size_states"] = int(ok.sum())
    res["spearman_same_size"] = spearman(same[ok], tv[ok])
    res["spearman_same_size_given_subcomplex_size"] = partial_spearman(same[ok], tv[ok], ksub[ok])
    out("")
    out("distance to training subcomplexes of the same size (%d of %d states have one)" % (ok.sum(), len(tv)))
    out("Spearman with error                                   %+.3f" % res["spearman_same_size"])
    out("   with the size of the subcomplex held fixed         %+.3f" % res["spearman_same_size_given_subcomplex_size"])
    o2 = np.argsort(same[ok]); t2 = tv[ok][o2]; h2 = len(o2) // 2
    res["same_size_nearest_half_error"] = float(t2[:h2].mean())
    res["same_size_farthest_half_error"] = float(t2[h2:].mean())
    out("error over the nearest half %.4f, over the farthest half %.4f (ratio %.1f)"
        % (res["same_size_nearest_half_error"], res["same_size_farthest_half_error"],
           res["same_size_farthest_half_error"] / max(res["same_size_nearest_half_error"], 1e-9)))
    res["same_size_risk_coverage"] = {q: round(float(t2[: max(1, int(round(len(o2) * q / 100.0)))].mean()), 4)
                                      for q in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)}
    out("risk-coverage: %s" % res["same_size_risk_coverage"])
    out("")

    # within each complex, where the number of chains in the complex cannot explain anything
    inside = {n: spearman(dist[which == n], tv[which == n]) for n in names if (which == n).sum() >= 8}
    vals = np.array([v for v in inside.values() if not math.isnan(v)])
    res["within_complex"] = {k: round(v, 3) for k, v in inside.items()}
    res["within_complex_median"] = float(np.median(vals))
    res["within_complex_positive"] = int((vals > 0).sum())
    res["within_complex_n"] = int(len(vals))
    out("within each complex of at least eight states: median %+.3f, positive in %d of %d"
        % (res["within_complex_median"], res["within_complex_positive"], res["within_complex_n"]))

    # within each subcomplex size, pooled over complexes
    bys = {}
    for k in sorted(set(ksub.tolist())):
        sel = ksub == k
        if sel.sum() >= 20: bys[int(k)] = round(spearman(dist[sel], tv[sel]), 3)
    res["within_subcomplex_size"] = bys
    out("within each subcomplex size: %s" % bys)

    # what the distance buys: the error over the states nearest the training pool
    order = np.argsort(dist)
    curve = {}
    for q in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        take = order[: max(1, int(round(len(order) * q / 100.0)))]
        curve[q] = round(float(tv[take].mean()), 4)
    res["risk_coverage"] = curve
    half = len(order) // 2
    res["nearest_half_error"] = float(tv[order[:half]].mean())
    res["farthest_half_error"] = float(tv[order[half:]].mean())
    out("error over the nearest half of states %.4f, over the farthest half %.4f (ratio %.1f)"
        % (res["nearest_half_error"], res["farthest_half_error"],
           res["farthest_half_error"] / max(res["nearest_half_error"], 1e-9)))
    out("risk-coverage (percent of states kept, nearest first): %s" % curve)

    json.dump({"steps": a.steps, "seeds": a.seeds, "graphs": a.graphs, "train_cap": a.train_cap,
               "summary": res, "per_seed": per_seed},
              open(os.path.join(a.outdir, "wl_state_distance.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "wl_state_distance.txt"), "w").write("\n".join(L) + "\n")
