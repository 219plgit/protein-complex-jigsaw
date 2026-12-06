"""Weisfeiler-Lehman labels for the output of a GFlowNet: sampled assembly pathways and their intermediates, grouped up to symmetry
(Supplementary Section S10.7).

A subcomplex gets a label by Weisfeiler-Lehman refinement of its own interfaces (subunit types and interface scores as colours); an
assembly tree gets a label from the labels of its subcomplexes, bottom-up. Subcomplexes, or trees, with the same label are counted as one.
The script checks the labels against the exact symmetries of the complex, and the grouped output of PCJ-GFN against exact answers.

  python3 wl_grouping.py --net hb|ring7|stack3|stack5|stack7|a7b7 [--kind gfn_wl|gfn|gfn_noenc] [--minutes 2] [--seed 22]

hb      haemoglobin, interfaces and scores of PDB 2QSP (examples/analyse/haemoglobin_2qsp_interfaces.csv)
ring7   ring of 7 identical subunits                      stack3, stack5, stack7   two stacked rings of 3, 5, 7 identical subunits
a7b7    ring of seven alpha on a ring of seven beta, with illustrative scores in which the alpha-alpha interface is the strongest
"""
import sys, os, json, math, time, random, argparse, csv, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "sweep"))
import numpy as np, torch
from torch import nn
import sweep
from sweep import Problem, Recursive, Table, nparams, full_metrics, KEEP
ROOT = os.path.join(HERE, "..", "..", "..")

def network(name):
    """names, types, {(i, j): (interface class, standardised score)}, numbers expected from pcjigsaw-analyse --same"""
    if name == "hb":
        rows = list(csv.DictReader(open(os.path.join(ROOT, "examples", "analyse", "haemoglobin_2qsp_interfaces.csv")))); names = list("ABCD")
        vals = [math.log1p(float(r["atom_pairs"])) for r in rows]; mean = sum(vals) / len(vals); sd = max((sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5, 1.0)
        E = {(names.index(r["protein_a"]), names.index(r["protein_b"])): (r["interface_kind"], max(-1.5, min(1.5, (v - mean) / sd))) for r, v in zip(rows, vals)}
        return names, ["alpha", "beta", "alpha", "beta"], E, dict(symmetries=2, trees=15, up_to_symmetry=9)
    if name == "ring7":
        n = 7; return [f"s{i + 1}" for i in range(n)], ["s"] * n, {(i, (i + 1) % n): ("ring", 0.0) for i in range(n)}, dict(symmetries=14, trees=462, up_to_symmetry=34)
    if name.startswith("stack"):
        n = int(name[5:]); names = [f"a{i + 1}" for i in range(n)] + [f"b{i + 1}" for i in range(n)]; E = {}
        for i in range(n): E[(i, (i + 1) % n)] = ("ring", 0.0); E[(n + i, n + (i + 1) % n)] = ("ring", 0.0); E[(i, n + i)] = ("stack", 0.0)
        return names, ["s"] * (2 * n), E, {3: dict(symmetries=12, trees=393, up_to_symmetry=39), 5: dict(symmetries=20, trees=770840, up_to_symmetry=38629),
                                           7: dict(symmetries=28, trees=2220473864, up_to_symmetry=79304900)}[n]
    if name == "a7b7":
        n = 7; names = [f"a{i + 1}" for i in range(n)] + [f"b{i + 1}" for i in range(n)]; E = {}
        for i in range(n):
            E[(i, (i + 1) % n)] = ("aa", 1.0); E[(n + i, n + (i + 1) % n)] = ("bb", -1.0); E[(i, n + i)] = ("ab1", 0.3); E[(i, n + (i + 1) % n)] = ("ab2", -0.3)
        return names, ["alpha"] * n + ["beta"] * n, E, dict(symmetries=7)
    raise SystemExit("unknown network")

def automorphisms(types, E):
    """Every relabelling of the subunits that keeps the types and the interface classes (backtracking search)."""
    n = len(types); col = [[None] * n for _ in range(n)]
    for (i, j), c in E.items(): col[i][j] = col[j][i] = c
    out = []; img = [-1] * n; used = [False] * n
    def go(i):
        if i == n: out.append(tuple(img)); return
        for v in range(n):
            if used[v] or types[v] != types[i] or any(col[i][k] != col[v][img[k]] for k in range(i)): continue
            img[i] = v; used[v] = True; go(i + 1); used[v] = False
        img[i] = -1
    go(0); return out

def mask_tables(n, group):
    """image of every bitmask under every symmetry"""
    N = 1 << n; ms = np.arange(N); out = []
    for g in group:
        t = np.zeros(N, dtype=np.int64)
        for i in range(n): t |= ((ms >> i) & 1) << g[i]
        out.append(t)
    return np.stack(out)

class Labels:
    """Weisfeiler-Lehman labels: one integer per distinct description; the same table serves subcomplexes and trees."""
    def __init__(self, types, E):
        self.n = len(types); self.types = types; self.table = {}; self.nb = [[] for _ in types]
        for (i, j), c in E.items(): self.nb[i].append((j, c)); self.nb[j].append((i, c))
    def intern(self, key): return self.table.setdefault(key, len(self.table))
    def subcomplex(self, m):
        nodes = [i for i in range(self.n) if m >> i & 1]; c = {i: self.intern(("type", self.types[i])) for i in nodes}
        for _ in range(len(nodes)):
            c2 = {i: self.intern((c[i], tuple(sorted((self.intern(("edge", e)), c[j]) for j, e in self.nb[i] if m >> j & 1)))) for i in nodes}
            stable = len(set(c2.values())) == len(set(c.values())); c = c2
            if stable: break
        return self.intern(("sub", tuple(sorted(c.values()))))
    def tree(self, top, kids, sub):
        """Label of an assembly tree; kids = {subcomplex: (part, part)} for every subcomplex of the tree with more than one subunit.
        Each subcomplex of the tree first gets a label from its own label and those of its two parts. The complex is then refined once
        more with the pathway written on it: a subunit is coloured by the subcomplexes it passes through, an interface by the step at
        which its two subunits come together."""
        memo = {}
        def lab(m):
            if m not in memo: memo[m] = sub[m] if m not in kids else self.intern(("join", sub[m], tuple(sorted((lab(kids[m][0]), lab(kids[m][1]))))))
            return memo[m]
        lab(top); chain = {i: [] for i in range(self.n)}; met = {}
        def walk(m):
            if m not in kids: return
            x, y = kids[m]; walk(x); walk(y)
            for i in range(self.n):
                if m >> i & 1: chain[i].append(memo[m])
                if x >> i & 1:
                    for j, e in self.nb[i]:
                        if y >> j & 1: met[(i, j)] = met[(j, i)] = memo[m]
        walk(top); c = {i: self.intern(("path", self.types[i], tuple(chain[i]))) for i in range(self.n)}
        for _ in range(self.n):
            c2 = {i: self.intern((c[i], tuple(sorted((self.intern(("edge", e, met[(i, j)])), c[j]) for j, e in self.nb[i])))) for i in range(self.n)}
            stable = len(set(c2.values())) == len(set(c.values())); c = c2
            if stable: break
        return self.intern(("tree", tuple(sorted(c.values()))))

def exact_iso_classes(P, types, E, sub, orbit_of):
    """Are two subcomplexes with the same label always the same up to relabelling? Exact test with networkx on one member of each orbit."""
    import networkx as nx
    from networkx.algorithms.isomorphism import categorical_node_match, categorical_edge_match
    def graph(m):
        G = nx.Graph(); G.add_nodes_from((i, dict(t=types[i])) for i in range(P.n) if m >> i & 1)
        G.add_edges_from((i, j, dict(c=c)) for (i, j), c in E.items() if m >> i & 1 and m >> j & 1); return G
    by = {}
    for m, l in sub.items(): by.setdefault(l, {}).setdefault(orbit_of[m], m)
    classes = 0; nm = categorical_node_match("t", None); em = categorical_edge_match("c", None)
    for l, reps in by.items():
        found = []
        for m in reps.values():
            g = graph(m)
            if not any(nx.is_isomorphic(g, h, node_match=nm, edge_match=em) for h in found): found.append(g)
        classes += len(found)
    return classes

def train(P, kind, minutes, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); t0 = time.time(); budget = 60 * minutes; steps = 0
    Recursive.ablate = {"gfn_noenc": "scalars", "gfn_wl": "wl"}.get(kind, "none"); model = Recursive(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    while time.time() - t0 < budget:                  # the flow-matching loop of ../sweep/sweep.py
        eps = max(0.0, 0.1 * (1 - (time.time() - t0) / (0.7 * budget))); visited = set()
        with torch.no_grad():
            for _ in range(4):
                todo = [P.full]
                while todo:
                    m = todo.pop()
                    if m & (m - 1) == 0: continue
                    visited.add(m); A, B, pot, _ = P.states[m]
                    pr = (1 - eps) * torch.softmax(model(P, m, torch.from_numpy(A), torch.from_numpy(B)), 0) + eps / len(A); i = int(torch.multinomial(pr, 1)); todo += [int(A[i]), int(B[i])]
        vis = sorted(visited); need = set(vis)
        for m in vis: need.update(P.states[m][0].tolist()); need.update(P.states[m][1].tolist())
        need = torch.tensor(sorted(need)); f = model.log_flow(P, need); pos = {int(m): i for i, m in enumerate(need.tolist())}; res = []
        for m in vis:
            A, B, pot, _ = P.states[m]; ia = torch.tensor([pos[x] for x in A.tolist()]); ib = torch.tensor([pos[x] for x in B.tolist()])
            res.append(f[pos[m]] - torch.logsumexp(torch.from_numpy(pot) + f[ia] + f[ib], 0))
        loss = (torch.stack(res) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); steps += 1
    model.eval(); return model, steps, round(time.time() - t0, 1)

def avoid(P, order, Qs, banned_lists):
    """For each list of banned subcomplexes: probability that an assembly tree contains none of them, when the splits of state m are
    drawn with probabilities Qs[m]. All lists are handled together (one row each)."""
    h = np.ones((len(banned_lists), 1 << P.n)); ban = {}
    for r, ms in enumerate(banned_lists):
        for m in ms: ban.setdefault(m, []).append(r)
    for m in order:
        A, B = P.states[m][0], P.states[m][1]; h[:, m] = (h[:, A] * h[:, B]) @ Qs[m]
        if m in ban: h[ban[m], m] = 0.0
    return h[:, P.full]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--kind", default="gfn_wl"); ap.add_argument("--minutes", type=float, default=2)
    ap.add_argument("--seed", type=int, default=22); ap.add_argument("--samples", type=int, default=20000); ap.add_argument("--outdir", default="results")
    a = ap.parse_args(); t0 = time.time(); names, types, E, expected = network(a.net); n = len(names)
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for (i, j), (c, w) in E.items(): adj[i, j] = adj[j, i] = 1; W[i, j] = W[j, i] = w
    P = Problem(adj, W); P.reach = P.exact_reach(); order = sorted(P.states, key=lambda m: bin(m).count("1")); inner = [m for m in order if m != P.full]
    out = dict(net=a.net, kind=a.kind, subunits=n, interfaces=len(E), subcomplexes=len(P.logZ), exact_logZ=P.logZ[P.full], expected_from_pcjigsaw_analyse=expected)
    if not any(w for _, w in E.values()): out["assembly_trees"] = int(round(math.exp(P.logZ[P.full])))

    # 1. the labels against the exact symmetries
    EC = {e: c for e, (c, w) in E.items()}             # interface classes; scores of one class may differ a little between copies (haemoglobin)
    group = automorphisms(types, EC); T = mask_tables(n, group); L = Labels(types, EC); sub = {m: L.subcomplex(m) for m in P.logZ}
    orbit_of = {m: int(T[:, m].min()) for m in P.logZ}; many = [m for m in P.logZ if m & (m - 1)]
    lab_orbits = {}
    for m in many: lab_orbits.setdefault(sub[m], set()).add(orbit_of[m])
    out["symmetries"] = len(group)
    out["subcomplex_labels"] = dict(subcomplexes=len(many), classes_under_the_symmetries=len({orbit_of[m] for m in many}), classes_up_to_relabelling=exact_iso_classes(P, types, EC, {m: sub[m] for m in many}, orbit_of),
                                    weisfeiler_lehman_labels=len(lab_orbits), labels_joining_several_symmetry_classes=sum(len(v) > 1 for v in lab_orbits.values()))
    # the exact Z(S) depends only on the interfaces inside S: subcomplexes with one label must have the same exact value
    spread = {}
    for m in many: spread.setdefault(sub[m], []).append(P.logZ[m])
    out["subcomplex_labels"]["max_spread_of_exact_logZ_within_a_label"] = float(max(max(v) - min(v) for v in spread.values()))

    # 2. train, and score against the exact calculation
    model, steps, secs = train(P, a.kind, a.minutes, a.seed); pol = Table(model, P); r = full_metrics(pol, P)
    out.update(steps=steps, train_seconds=secs, minutes=a.minutes, seed=a.seed, parameters=nparams(model.flow_wl) if a.kind == "gfn_wl" else nparams(model), flow={k: r[k] for k in KEEP},
               learned_logZ=float(pol.t[P.full]), logZ_error=float(pol.t[P.full]) - P.logZ[P.full])
    # 3. does the policy treat symmetric subcomplexes alike? largest difference of learned log F between a subcomplex and its images
    t = pol.t.numpy(); ms = np.array(many); out["policy_symmetry"] = dict(max_difference_of_log_flow_between_symmetric_subcomplexes=float(np.abs(t[T[:, ms]] - t[ms][None]).max()),
                                                                         max_difference_within_a_label=float(max(max(t[m] for m in v) - min(t[m] for m in v) for v in
                                                                                                                 [[m for m in many if sub[m] == l] for l in lab_orbits])))
    Qs = {}; Ps = {}
    with torch.no_grad():
        for m in order:
            A, B, _, p = P.states[m]; Qs[m] = torch.softmax(pol(P, m, torch.from_numpy(A), torch.from_numpy(B)).double(), 0).numpy(); Ps[m] = p.astype(np.float64)

    # 4. classes of intermediates: probability that a pathway passes through at least one subcomplex with the label ("any copy")
    labs = sorted({sub[m] for m in inner if m & (m - 1)}); lists = [[m for m in inner if sub[m] == l] for l in labs]
    ex = 1 - avoid(P, order, Ps, lists); gf = 1 - avoid(P, order, Qs, lists); rows = []
    for l, ms_, e, g in zip(labs, lists, ex, gf):
        m = ms_[0]; rows.append(dict(example="+".join(names[i] for i in range(n) if m >> i & 1), size=bin(m).count("1"), copies=len(ms_), exact_any_copy=float(e), gfn_any_copy=float(g),
                                     exact_one_copy=float(P.reach.get(m, 0.0))))
    rows.sort(key=lambda x: (x["size"], -x["exact_any_copy"]))
    out["intermediate_classes"] = dict(classes=len(labs), max_abs_error=float(np.abs(ex - gf).max()), mean_abs_error=float(np.abs(ex - gf).mean()), correlation=float(np.corrcoef(ex, gf)[0, 1]) if len(labs) > 2 else None,
                                       rows=rows if len(rows) <= 60 else [x for x in rows if x["size"] <= 3] + sorted(rows, key=lambda x: -x["exact_any_copy"])[:30])

    # 5. whole pathways: classes of assembly trees
    def canon(masks): return min(tuple(sorted(T[g, masks].tolist())) for g in range(len(group)))
    if len(P.logZ) <= 1200 and expected.get("trees", 10 ** 9) <= 10 ** 6:      # every tree is listed: exact probability and probability under the policy
        def trees(m):
            if m & (m - 1) == 0: yield (), 1.0, 1.0, {}
            else:
                A, B = P.states[m][0].tolist(), P.states[m][1].tolist()
                for i, (x, y) in enumerate(zip(A, B)):
                    for ta, pa, qa, ka in trees(x):
                        for tb, pb, qb, kb in trees(y): yield (m,) + ta + tb, Ps[m][i] * pa * pb, Qs[m][i] * qa * qb, {m: (x, y), **ka, **kb}
        cls = {}; wl = {}; ntrees = 0; wl_of = {}
        for masks, p, q, kids in trees(P.full):
            ntrees += 1; c = canon(np.array(masks)); e = cls.setdefault(c, [0.0, 0.0, 0]); e[0] += p; e[1] += q; e[2] += 1
            l = L.tree(P.full, kids, sub); wl_of.setdefault(l, set()).add(c)
        pe = np.array([v[0] for v in cls.values()]); pq = np.array([v[1] for v in cls.values()])
        out["tree_classes"] = dict(listed=True, assembly_trees=ntrees, classes_under_the_symmetries=len(cls), weisfeiler_lehman_tree_labels=len(wl_of), labels_joining_several_classes=sum(len(v) > 1 for v in wl_of.values()),
                                   total_variation_between_class_distributions=float(0.5 * np.abs(pe - pq).sum()), total_variation_between_tree_distributions=None,
                                   largest_class=dict(trees=int(max(v[2] for v in cls.values())), exact=float(pe.max()), gfn=float(pq[int(pe.argmax())])))
    else:                                              # too many trees to list: sample from the policy and group
        rng = np.random.default_rng(a.seed); seen = set(); cl = {}; wl_of = {}; lw = []
        for _ in range(a.samples):
            todo = [P.full]; masks = []; kids = {}; s = 0.0
            while todo:
                m = todo.pop()
                if m & (m - 1) == 0: continue
                i = int(rng.choice(len(Qs[m]), p=Qs[m])); x, y = int(P.states[m][0][i]), int(P.states[m][1][i]); masks.append(m); kids[m] = (x, y); todo += [x, y]
                s += math.log(Ps[m][i]) - math.log(Qs[m][i])
            lw.append(s); seen.add(tuple(sorted(masks))); c = canon(np.array(masks)); cl[c] = cl.get(c, 0) + 1; wl_of.setdefault(L.tree(P.full, kids, sub), set()).add(c)
        lw = np.array(lw); w = np.exp(lw - lw.max()); top = max(cl.values())
        out["tree_classes"] = dict(listed=False, sampled_pathways=a.samples, distinct_pathways=len(seen), distinct_classes_under_the_symmetries=len(cl), distinct_weisfeiler_lehman_tree_labels=len(wl_of),
                                   labels_joining_several_classes=sum(len(v) > 1 for v in wl_of.values()), most_frequent_class_count=top, classes_seen_more_than_once=sum(v > 1 for v in cl.values()),
                                   effective_sample_size_fraction=float(w.sum() ** 2 / (w ** 2).sum() / len(w)))
    out["seconds"] = round(time.time() - t0, 1); os.makedirs(os.path.join(HERE, a.outdir), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, a.outdir, f"{a.net}_{a.kind}_{a.seed}.json"), "w"), indent=1)
    show = {k: v for k, v in out.items() if k not in ("intermediate_classes",)}; show["intermediate_classes"] = {k: v for k, v in out["intermediate_classes"].items() if k != "rows"}
    print(json.dumps(show, indent=1), flush=True)
    for x in out["intermediate_classes"]["rows"][:12]: print("  ", x, flush=True)
