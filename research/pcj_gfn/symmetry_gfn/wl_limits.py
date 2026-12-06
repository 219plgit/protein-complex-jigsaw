"""What the Weisfeiler-Lehman description can and cannot tell apart (Supplementary Proposition on PCJ-WLGFN, Section S10.7).

PCJ-WLGFN computes its estimate log F(S) from a description d(S) of the subcomplex S. It can be exact only if the exact log Z takes
one value on all subcomplexes with the same description; otherwise half the largest gap of log Z within a description is a lower
bound on its error on at least one of them. This script
  1. gives the counter-example: a prism and the complete bipartite network K3,3 (six subunits, three interfaces each, equal scores)
     have the same description and the same Weisfeiler-Lehman label, and different numbers of assembly trees; joined into one complex
     of 13 subunits through a linker, they are two subcomplexes of one complex with the same description;
  2. measures, on the complexes of the article, the largest gap of the exact log Z among subcomplexes with the same description.

  python3 wl_limits.py            ->  results/wl_limits.json
"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "neural"))
import numpy as np, torch
import wl_grouping as g
from wl_grouping import Problem, Recursive, Labels, network

def description(P, masks):
    """The input of PCJ-WLGFN for each subcomplex: four summary numbers and the pooled Weisfeiler-Lehman features (train_recursive.py)."""
    idx = torch.tensor(masks); M = P.bits[idx].double(); k = M.sum(1); pair = M[:, :, None] * M[:, None, :]; A = P.tadj[None].double() * pair; W = P.tW[None].double()   # in double precision, to compare
    deg = A.sum(-1); e = deg.sum(1) / 2; strength = (A * W).sum(-1)
    sc = torch.stack([torch.log(k), e / k, (e - k + 1) / k, (A * W).sum((1, 2)) / (2 * e.clamp(min=1))], 1)
    return torch.cat([sc, Recursive.wl_features(A, A * W, M, deg, strength, k)], 1).numpy()

def problem(n, edges, w=0.0):
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for i, j in edges: adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = w
    return Problem(adj, W)

def gap_within_description(P, step=1e-6):
    """Subcomplexes are given the same description when all their numbers agree to within the step (two rounding grids, joined, so
    that a value lying on a rounding boundary does not split a group)."""
    many = [m for m in P.logZ if m & (m - 1)]; D = description(P, many); parent = list(range(len(many)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for shift in (0.0, 0.5):
        seen = {}
        for i, key in enumerate(np.floor(D / step + shift).astype(np.int64)):
            j = seen.setdefault(key.tobytes(), i)
            if j != i: parent[find(i)] = find(j)
    groups = {}
    for i, m in enumerate(many): groups.setdefault(find(i), []).append(P.logZ[m])
    return dict(subcomplexes=len(many), distinct_descriptions=len(groups), distinct_exact_values=len({round(P.logZ[m], 6) for m in many}),
                largest_gap_of_exact_logZ_within_a_description=float(max(max(v) - min(v) for v in groups.values())))

if __name__ == "__main__":
    out = {}
    prism = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]; k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
    Pp, Pk = problem(6, prism), problem(6, k33); full = 63
    # one table of labels for both, so that the integers are comparable
    Lb = Labels(["s"] * 6, {e: "i" for e in prism}); lp = Lb.subcomplex(full); Lb.nb = [[] for _ in range(6)]
    for i, j in k33: Lb.nb[i].append((j, "i")); Lb.nb[j].append((i, "i"))
    lk = Lb.subcomplex(full); dp, dk = description(Pp, [full])[0], description(Pk, [full])[0]
    out["prism_and_K33"] = dict(assembly_trees_prism=int(round(math.exp(Pp.logZ[full]))), assembly_trees_K33=int(round(math.exp(Pk.logZ[full]))), same_weisfeiler_lehman_label=bool(lp == lk),
                                largest_difference_of_description=float(np.abs(dp - dk).max()), gap_of_exact_logZ=float(abs(Pp.logZ[full] - Pk.logZ[full])))
    out["prism_and_K33"]["lower_bound_on_error_of_log_F_on_one_of_them"] = out["prism_and_K33"]["gap_of_exact_logZ"] / 2
    # the two as subcomplexes of one complex: prism on 0-5, linker 6 bound to 0 and to 7, K3,3 on 7-12
    joined = prism + [(0, 6), (6, 7)] + [(7 + i, 7 + j) for i, j in k33]; Pj = problem(13, joined); a, b = 63, 63 << 7; d = description(Pj, [a, b])
    out["joined_in_one_complex_of_13"] = dict(exact_logZ=[Pj.logZ[a], Pj.logZ[b]], largest_difference_of_description=float(np.abs(d[0] - d[1]).max()), **gap_within_description(Pj))
    # the complexes of the article
    from common_v2 import arc_problem
    import tempfile
    out["7ARC"] = gap_within_description(arc_problem(cache=os.path.join(tempfile.gettempdir(), "pcj_arc_problem.pkl")))   # the cache is kept out of the repository
    for net in ("hb", "ring7", "stack3", "stack5", "stack7", "a7b7"):
        names, types, E, _ = network(net); n = len(names); adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
        for (i, j), (c, w) in E.items(): adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = w
        out[net] = gap_within_description(Problem(adj, W))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True); json.dump(out, open(os.path.join(HERE, "results", "wl_limits.json"), "w"), indent=1); print(json.dumps(out, indent=1))
