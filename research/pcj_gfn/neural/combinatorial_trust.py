"""Can the combinatorics of the interface network say where a distilled sampler can be trusted, without
Weisfeiler-Lehman features?

design_trust_region.py found that at a fixed number of subunits the Weisfeiler-Lehman distance to the
training pool predicts the error of a distilled sampler, but only because it measures how dense the network
is, and in the opposite direction to the obvious one: the networks farthest from the pool are the easiest.
This script asks whether plain combinatorial quantities do the same job, and better.

Two families are kept apart, because they cost different things.

  Cheap.  Computable from the interface network alone, in time polynomial in the number of subunits, with no
  enumeration of subcomplexes: the number of interfaces and independent loops, the number of spanning trees
  by Kirchhoff's theorem, the algebraic connectivity of the Laplacian, the number of bridges, and the
  spread of the degrees.  A trust metric is only useful if it can be had before the exact calculation is
  run, and these can.

  Exact.  The flow quantities themselves: the weighted number of assembly trees, the entropy of the exact
  split distribution, the number of states that offer a choice.  These describe the answer, so they explain
  the error rather than predict it; they are reported for comparison and marked as such.

The networks are the ones of design_trust_region.py, regenerated from the same seeds in the same order, and
the script checks that they are the same networks before using its stored errors.

    python3 -I combinatorial_trust.py --results design_trust_region.json
"""
import argparse, json, math, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))

from common_v2 import released
from wl_state_distance import spearman, partial_spearman


def cheap_descriptors(adj):
    """Combinatorial descriptions of an interface network, none of which enumerates a subcomplex."""
    n = adj.shape[0]
    deg = adj.sum(1)
    e = int(adj.sum() // 2)
    lap = np.diag(deg) - adj
    # Kirchhoff: any cofactor of the Laplacian counts the spanning trees; its logarithm keeps it finite
    sign, logdet = np.linalg.slogdet(lap[1:, 1:])
    spanning = float(logdet) if sign > 0 else float("-inf")
    ev = np.sort(np.linalg.eigvalsh(lap))
    bridges = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                a = adj.copy(); a[i, j] = a[j, i] = 0
                # a bridge is an interface whose removal disconnects the network
                seen, stack = {0}, [0]
                while stack:
                    u = stack.pop()
                    for v in range(n):
                        if a[u, v] and v not in seen:
                            seen.add(v); stack.append(v)
                bridges += len(seen) < n
    tri = float(np.trace(np.linalg.matrix_power(adj, 3)) / 6.0)
    return {"interfaces": e, "loops": e - n + 1, "log_spanning_trees": spanning,
            "algebraic_connectivity": float(ev[1]), "spectral_gap": float(ev[-1] - ev[1]),
            "bridges": int(bridges), "degree_spread": float(deg.std()),
            "min_degree": float(deg.min()), "triangles": tri}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="design_trust_region.json")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    D = json.load(open(a.results))
    rows = D["rows"]
    modular_graph, _ = released()

    # the same networks, from the same seeds, in the same order
    by_size = {}
    for size in D["sizes"]:
        rng = random.Random(D["test_seed"] + size)
        made, got = 0, []
        while made < D["networks"]:
            modular = made % 2 == 0
            adj, w, _ = modular_graph(size, rng, modular=modular)
            n = adj.shape[0]
            if int(adj.sum() // 2) < n - 1:
                continue
            got.append((adj, modular)); made += 1
        by_size[size] = got

    feats, errs, sizes = [], [], []
    for size in D["sizes"]:
        g = [r for r in rows if r["size"] == size]
        assert len(g) == len(by_size[size]), (size, len(g), len(by_size[size]))
        for r, (adj, modular) in zip(g, by_size[size]):
            d = cheap_descriptors(adj)
            assert d["interfaces"] == r["interfaces"] and d["loops"] == r["loops"], \
                ("the regenerated network is not the one that was measured", size, d, r)
            d["modular"] = float(modular)
            d["[exact] log_trees"] = math.log(max(r["states"], 1))
            d["[exact] choice_states"] = float(r["states"])
            d["[WL] nearest_distance"] = r["nearest_wl"]
            d["[WL] mean_distance"] = r["mean_wl"]
            feats.append(d); errs.append(r["error"]); sizes.append(size)
    errs = np.array(errs); sizes = np.array(sizes)
    keys = list(feats[0])
    out("%d networks at %s subunits, errors taken from %s" % (len(errs), D["sizes"], a.results))
    out("")
    out("Spearman with the error, within each size (the number of subunits explains nothing):")
    out("%-28s %8s %8s %8s   %s" % ("", *[("%d" % s) for s in D["sizes"]], "| loops"))
    table = {}
    for k in keys:
        v = np.array([f[k] for f in feats], float)
        row = [spearman(v[sizes == s], errs[sizes == s]) for s in D["sizes"]]
        # what each one keeps once the number of loops is held fixed
        lo = np.array([f["loops"] for f in feats], float)
        part = [partial_spearman(v[sizes == s], errs[sizes == s], lo[sizes == s]) for s in D["sizes"]]
        table[k] = {"within": [round(x, 3) for x in row], "given_loops": [round(x, 3) for x in part]}
        out("%-28s %+8.3f %+8.3f %+8.3f   %s" % (k, row[0], row[1], row[2],
                                                 " ".join("%+.2f" % p for p in part)))
    out("")
    best = sorted(((np.mean(np.abs(table[k]["within"])), k) for k in keys if not k.startswith("[")),
                  reverse=True)[:3]
    out("strongest of the cheap descriptors, by mean |rho| over the three sizes: %s"
        % ", ".join("%s %.2f" % (k, m) for m, k in best))

    json.dump({"results": a.results, "sizes": D["sizes"], "table": table},
              open(os.path.join(a.outdir, "combinatorial_trust.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "combinatorial_trust.txt"), "w").write("\n".join(L) + "\n")
