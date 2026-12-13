"""Where alternative pathways converge, and whether the sampler finds it.

Intermediates are grouped into classes by Weisfeiler-Lehman refinement, which on these models gives exactly the
classes under the symmetries (checked by ``wl_grouping.py``).  For each class this script computes the probability
that an assembly tree visits at least one of its members: a tree that contains several members counts once, so a
class cannot look obligatory merely by having many copies.  The probability is computed exactly twice, with equal
weights on every join and with the declared interface scores, which separates two things PCJ keeps apart:

  * a class visited by almost every tree under both weightings is a bottleneck of the accepted model;
  * a class that gains its support only once the scores are applied is a preference induced by the evidence.

A PCJ-WLGFN sampler is then trained on the same model and asked for the same quantity, which is the quantity a
biologist would act on, rather than the mean error over single splits.

  python3 -I class_convergence.py --net a7b7 --minutes 3 --seed 22
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sweep"))

from sweep import Problem, Table, full_metrics, nparams, KEEP
from wl_grouping import Labels, automorphisms, avoid, mask_tables, network, train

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



def problem(adj, W):
    P = Problem(adj, W)
    P.reach = P.exact_reach()
    return P


def split_probabilities(P, order):
    return {m: P.states[m][3].astype(np.float64) for m in order}


def avoid_full(P, order, Qs, banned_lists):
    """``wl_grouping.avoid``, keeping the whole table: h[r, m] is the probability that the tree built below m
    contains none of the subcomplexes of list r."""
    h = np.ones((len(banned_lists), 1 << P.n))
    ban = {}
    for r, ms in enumerate(banned_lists):
        for m in ms:
            ban.setdefault(m, []).append(r)
    for m in order:
        A, B = P.states[m][0], P.states[m][1]
        h[:, m] = (h[:, A] * h[:, B]) @ Qs[m]
        if m in ban:
            h[ban[m], m] = 0.0
    return h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="a7b7")
    ap.add_argument("--kind", default="gfn_wl")
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--top", type=int, default=12, help="classes reported in full")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()

    L_out = []
    out_line = lambda t: (L_out.append(t), print(t, flush=True))[0]
    names, types, E, expected = network(a.net)
    n = len(names)
    adj = np.zeros((n, n), dtype=np.float32)
    W = np.zeros((n, n), dtype=np.float32)
    for (i, j), (c, w) in E.items():
        adj[i, j] = adj[j, i] = 1
        W[i, j] = W[j, i] = w

    Pw = problem(adj, W)                       # the declared scores
    Pe = problem(adj, np.zeros_like(W))        # equal weights on every join
    order = sorted(Pw.states, key=lambda m: bin(m).count("1"))
    inner = [m for m in order if m != Pw.full]
    out = dict(net=a.net, subunits=n, interfaces=len(E), subcomplexes=len(Pw.logZ), seed=a.seed,
               exact_logZ_weighted=Pw.logZ[Pw.full], exact_logZ_equal=Pe.logZ[Pe.full])

    # classes of intermediates: Weisfeiler-Lehman labels, checked against the symmetries of the model
    EC = {e: c for e, (c, w) in E.items()}
    group = automorphisms(types, EC)
    T = mask_tables(n, group)
    lab = Labels(types, EC)
    sub = {m: lab.subcomplex(m) for m in Pw.logZ}
    orbit_of = {m: int(T[:, m].min()) for m in Pw.logZ}
    many = [m for m in inner if m & (m - 1)]
    classes = {}
    for m in many:
        classes.setdefault(sub[m], []).append(m)
    joins = sum(len({orbit_of[m] for m in ms}) > 1 for ms in classes.values())
    out["symmetries"] = len(group)
    out["classes"] = dict(subcomplexes=len(many), classes=len(classes), labels_joining_several_symmetry_classes=joins)
    out_line("%s: %d subunits, %d interfaces, %d subcomplexes of two or more chains in %d classes (%d symmetries)"
             % (a.net, n, len(E), len(many), len(classes), len(group)))

    labs = sorted(classes)
    lists = [classes[l] for l in labs]
    exact_w = 1 - avoid(Pw, order, split_probabilities(Pw, order), lists)
    exact_e = 1 - avoid(Pe, order, split_probabilities(Pe, order), lists)

    # the sampler, trained on the scored model, asked for the same quantity
    model, steps, secs = train(Pw, a.kind, a.minutes, a.seed)
    pol = Table(model, Pw)
    metrics = full_metrics(pol, Pw)
    Qs = {}
    with torch.no_grad():
        for m in order:
            A, B, _, _ = Pw.states[m]
            Qs[m] = torch.softmax(pol(Pw, m, torch.from_numpy(A), torch.from_numpy(B)).double(), 0).numpy()
    sampled_w = 1 - avoid(Pw, order, Qs, lists)
    out["sampler"] = dict(kind=a.kind, minutes=a.minutes, steps=steps, train_seconds=secs,
                          parameters=nparams(model.flow_wl) if a.kind == "gfn_wl" else nparams(model),
                          **{k: metrics[k] for k in KEEP})

    rows = []
    for l, ms, ew, ee, gw in zip(labs, lists, exact_w, exact_e, sampled_w):
        m = ms[0]
        rows.append(dict(example="+".join(names[i] for i in range(n) if m >> i & 1), size=bin(m).count("1"),
                         copies=len(ms), visit_weighted=float(ew), visit_equal=float(ee), visit_sampled=float(gw),
                         gain_from_scores=float(ew - ee), one_copy_weighted=float(Pw.reach.get(m, 0.0))))
    rows.sort(key=lambda r: -r["visit_weighted"])
    out["rows"] = rows

    # how well the sampler recovers the quantity, overall and where it matters
    def spearman(x, y):
        rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
        rx, ry = rx - rx.mean(), ry - ry.mean()
        return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))
    k = min(a.top, len(rows))
    top = rows[:k]
    out["recovery"] = dict(
        classes=len(rows), top=k,
        max_abs_error=float(np.abs(exact_w - sampled_w).max()),
        mean_abs_error=float(np.abs(exact_w - sampled_w).mean()),
        spearman_all=spearman(exact_w, sampled_w),
        max_abs_error_top=max(abs(r["visit_weighted"] - r["visit_sampled"]) for r in top),
        spearman_top=spearman([r["visit_weighted"] for r in top], [r["visit_sampled"] for r in top]),
        top_class_is_first_under_the_sampler=bool(max(rows, key=lambda r: r["visit_sampled"])["example"] == rows[0]["example"]),
    )

    # convergence: for the most visited classes, the first joins of the complex that still reach them
    A0, B0 = Pw.states[Pw.full][0], Pw.states[Pw.full][1]
    p0 = Pw.states[Pw.full][3].astype(np.float64)
    conv = []
    by_label = {l: ms for l, ms in zip(labs, lists)}
    ew_of = {l: float(e) for l, e in zip(labs, exact_w)}
    best = sorted(labs, key=lambda l: -ew_of[l])[:k]
    H = avoid_full(Pw, order, split_probabilities(Pw, order), [by_label[l] for l in best])
    for r, l in enumerate(best):
        ms = by_label[l]
        cond = []
        for i in range(len(A0)):
            x, y = int(A0[i]), int(B0[i])
            cond.append(dict(split=i, probability=float(p0[i]), visit=float(1 - H[r, x] * H[r, y])))
        reach = [c for c in cond if c["visit"] > 0.5]
        any_route = [c for c in cond if c["visit"] > 1e-9]
        m0 = ms[0]
        conv.append(dict(example="+".join(names[i] for i in range(n) if m0 >> i & 1), copies=len(ms),
                         visit_weighted=ew_of[l], first_splits=len(cond),
                         first_splits_that_can_reach_it=len(any_route),
                         first_splits_reaching_it_above_half=len(reach),
                         probability_of_those_splits=float(sum(c["probability"] for c in reach)),
                         most_likely_route_visit=float(max(c["visit"] for c in cond))))
    out["convergence"] = conv

    out_line("\nclasses of intermediates, most visited first (visit = share of trees through at least one member)")
    out_line("%-22s %5s %7s %8s %8s %8s %9s" % ("class", "size", "copies", "equal", "scored", "sampler", "gain"))
    for r in rows[:k]:
        out_line("%-22s %5d %7d %8.3f %8.3f %8.3f %+9.3f"
                 % (r["example"][:22], r["size"], r["copies"], r["visit_equal"], r["visit_weighted"],
                    r["visit_sampled"], r["gain_from_scores"]))
    g = sorted(rows, key=lambda r: -r["gain_from_scores"])[:5]
    out_line("\nlargest gains from the scores (candidate preferences rather than bottlenecks)")
    for r in g:
        out_line("  %-22s size %d, equal %.3f -> scored %.3f (sampler %.3f)"
                 % (r["example"][:22], r["size"], r["visit_equal"], r["visit_weighted"], r["visit_sampled"]))
    out_line("\nsampler against the exact answer: mean absolute error %.4f over %d classes, largest %.4f; "
             "on the %d most visited, largest %.4f" % (out["recovery"]["mean_abs_error"], len(rows),
             out["recovery"]["max_abs_error"], k, out["recovery"]["max_abs_error_top"]))
    out_line("rank agreement: Spearman %.3f over all classes, %.3f over the %d most visited; the most visited "
             "class is also first under the sampler: %s" % (out["recovery"]["spearman_all"],
             out["recovery"]["spearman_top"], k, out["recovery"]["top_class_is_first_under_the_sampler"]))
    out_line("\nconvergence of the first join (%d splits of the whole complex)" % len(A0))
    for c in conv:
        out_line("  %-22s visited by %.3f of trees; %d of %d first joins can reach it, %d with probability "
                 "above a half (those carry %.3f of the first joins)"
                 % (c["example"][:22], c["visit_weighted"], c["first_splits_that_can_reach_it"],
                    c["first_splits"], c["first_splits_reaching_it_above_half"],
                    c["probability_of_those_splits"]))

    os.makedirs(a.outdir, exist_ok=True)
    json.dump(out, open(os.path.join(a.outdir, "class_convergence_%s.json" % a.net), "w"), indent=1)
    open(os.path.join(a.outdir, "class_convergence_%s.txt" % a.net), "w").write("\n".join(L_out) + "\n")
