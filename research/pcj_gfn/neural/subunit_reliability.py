"""Can a number be put on each subunit of a designed complex, saying how far the fast answer can be trusted
around it?

combinatorial_trust.py found that the accuracy of a distilled sampler on a network of a given size is
predicted by the algebraic connectivity of its interface graph, better than by the Weisfeiler-Lehman
distance and as well as by quantities that need the exact calculation.  That is one number for the whole
complex.  A designer wants it per subunit: which parts of the proposed complex is the fast answer sound
around, and which parts should be checked exactly.

The measured quantity is defined here as the mean error of the sampler over the choice states that contain
the subunit: how well the split probabilities are reproduced in the part of the assembly where it appears.
Against it are put scores that cost no exact calculation:

  fiedler          how far the subunit sits from the weakest cut of the network, by the eigenvector of the
                   second Laplacian eigenvalue; small means the subunit lies on the cut
  degree           its number of interfaces
  strength         the sum of its interface scores
  triangles        closed triangles through it
  lambda2_without  the algebraic connectivity of the network with the subunit removed, which says how much
                   of the connectivity it is responsible for

Each is correlated with the measured error across the subunits of one network, so the size of the complex
and everything else about it are held fixed by construction; the correlations are then collected over many
networks.

    python3 -I subunit_reliability.py --sizes 12 14 16 --networks 30
"""
import argparse, json, math, os, random, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))

from transfer_wl import published_recursive, synthetic_problems, distil, table_policy
from design_trust_region import test_networks
from common import Problem


def sparse_networks(seed, size, count, extra):
    """Connected networks with few interfaces: a random spanning tree plus ``extra`` more.

    The published generator makes dense modular networks, in which no interface is a bridge.  A designed
    complex need not be dense, and a sparse one has bridges: interfaces whose loss disconnects it.  These
    are the networks the dense study could say nothing about.
    """
    rng = random.Random(seed)
    made = 0
    while made < count:
        order = list(range(size)); rng.shuffle(order)
        adj = np.zeros((size, size), dtype=np.float32)
        for i in range(1, size):                       # a uniform-ish spanning tree
            j = order[rng.randrange(i)]
            adj[order[i], j] = adj[j, order[i]] = 1
        pairs = [(i, j) for i in range(size) for j in range(i + 1, size) if not adj[i, j]]
        rng.shuffle(pairs)
        for i, j in pairs[:extra]:
            adj[i, j] = adj[j, i] = 1
        W = np.zeros((size, size), dtype=np.float32)
        for i in range(size):
            for j in range(i + 1, size):
                if adj[i, j]:
                    W[i, j] = W[j, i] = max(-1.5, min(1.5, rng.gauss(0.0, 1.0)))
        P = Problem(adj, W)
        if P.full not in P.logZ or not P.choice:
            continue
        P.modular = False
        made += 1
        yield P
from wl_state_distance import spearman


def subunit_scores(adj, W):
    """Per-subunit descriptions of an interface network, none of which enumerates a subcomplex."""
    n = adj.shape[0]
    deg = adj.sum(1)
    lap = np.diag(deg) - adj
    ev, evec = np.linalg.eigh(lap)
    fiedler = evec[:, 1]
    tri = np.diag(np.linalg.matrix_power(adj, 3)) / 2.0
    without = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        a = adj[np.ix_(keep, keep)]
        l2 = np.sort(np.linalg.eigvalsh(np.diag(a.sum(1)) - a))[1]
        without.append(float(l2))
    return {"fiedler": np.abs(fiedler), "degree": deg.astype(float),
            "strength": (adj * W).sum(1), "triangles": tri,
            "lambda2_without": np.array(without)}


def per_subunit_error(policy, P, states):
    """Mean error of the sampler over the sampled choice states that contain each subunit."""
    n = P.n
    tot, cnt = np.zeros(n), np.zeros(n)
    for m in states:
        A, B, _, p = P.states[m]
        q = torch.softmax(policy(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0).numpy()
        tv = 0.5 * float(np.abs(q - p).sum())
        for i in range(n):
            if m >> i & 1:
                tot[i] += tv; cnt[i] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), cnt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 14, 16])
    ap.add_argument("--networks", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[22, 23, 24])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--graphs", type=int, default=96)
    ap.add_argument("--states", type=int, default=600)
    ap.add_argument("--test-seed", type=int, default=9001)
    ap.add_argument("--sparse-extra", type=int, default=-1,
                    help="if given, use sparse networks: a spanning tree plus this many interfaces")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    Recursive = published_recursive()
    models = []
    for s in a.seeds:
        model, secs = distil(Recursive, synthetic_problems(s, a.graphs), a.steps, s)
        models.append(model); out("seed %d distilled in %.0f s" % (s, secs))

    keys = ["fiedler", "degree", "strength", "triangles", "lambda2_without"]
    rows = []
    for size in a.sizes:
        out("\n%d subunits: %d networks%s" % (size, a.networks,
        "" if a.sparse_extra < 0 else " (sparse: a spanning tree plus %d interfaces)" % a.sparse_extra))
        gen = (sparse_networks(a.test_seed + size, size, a.networks, a.sparse_extra)
               if a.sparse_extra >= 0 else test_networks(a.test_seed + size, size, a.networks))
        for i, P in enumerate(gen):
            rng = random.Random(a.test_seed + size * 1000 + i)
            ms = sorted(P.choice)
            if len(ms) > a.states:
                ms = sorted(rng.sample(ms, a.states))
            err = np.mean([per_subunit_error(table_policy(m, P), P, ms)[0] for m in models], 0)
            adj = P.tadj.numpy(); W = P.tW.numpy()
            sc = subunit_scores(adj, W)
            ok = ~np.isnan(err)
            rows.append({"size": size, "network": i, "subunits": int(P.n),
                         "error": err[ok].tolist(),
                         **{k: sc[k][ok].tolist() for k in keys},
                         "rho": {k: round(spearman(sc[k][ok], err[ok]), 3) for k in keys}})
        out("   done")

    res = {}
    out("")
    out("across the subunits of one network, Spearman of each score with the measured error")
    out("%-18s%s" % ("", "".join("%-24s" % ("%d subunits" % s) for s in a.sizes)))
    for k in keys:
        line = []
        for size in a.sizes:
            v = np.array([r["rho"][k] for r in rows if r["size"] == size], float)
            v = v[~np.isnan(v)]
            line.append("%+.3f  (%d of %d >0)" % (np.median(v), int((v > 0).sum()), len(v)))
            res.setdefault(k, {})["size_%d" % size] = {"median": round(float(np.median(v)), 3),
                                                       "positive": int((v > 0).sum()), "n": len(v)}
        out("%-18s%s" % (k, "".join("%-24s" % x for x in line)))

    # pooled over every subunit of every network, with the network's own mean taken out of both
    out("")
    for k in keys:
        x, y = [], []
        for r in rows:
            e = np.array(r["error"]); s = np.array(r[k])
            if len(e) < 3: continue
            x.append(s - s.mean()); y.append(e - e.mean())
        rho = spearman(np.concatenate(x), np.concatenate(y))
        res.setdefault(k, {})["pooled_within_network"] = round(rho, 3)
        out("pooled within networks, %-18s %+.3f" % (k + ":", rho))

    json.dump({"sizes": a.sizes, "networks": a.networks, "seeds": a.seeds,
               "sparse_extra": a.sparse_extra, "summary": res, "rows": rows},
              open(os.path.join(a.outdir, "subunit_reliability.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "subunit_reliability.txt"), "w").write("\n".join(L) + "\n")
