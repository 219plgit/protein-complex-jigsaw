"""Two ideas on folding together, tested on the 25 complexes with reported subcomplexes (cofold_features.json).

(1) Interlocked pairs.  Two chains that cannot be pulled apart in a straight line (pair_free = 0) cannot have met as two folded
    bodies; they fold together and should form early.  Written before the calculation: interlocked pairs close earlier than the
    other interfaces of their complex, also beyond size; and joining them first improves the predicted order.
    Read-outs: how many interfaces are interlocked; how often the pair is itself a reported subcomplex; the Spearman correlation of
    pair_free with the closing step within each complex (positive = as predicted), as it is and beyond size; and the reported
    subcomplexes recovered by the three methods when the interlocked pairs are joined first (their size multiplied by 100).
(2) Assembly during translation.  If a subunit engages its partners while it is being made, the interfaces near its N-terminus are
    available first.  Written before the calculation: interfaces that close early lie nearer the N-terminus.  Read-outs: the
    correlation of the position of the interface along the chain (mean and smaller of the two chains) with the closing step within
    each complex (positive = as predicted); and, chain by chain, the same for the interfaces of one chain with its own position.

  python3 cofold_test.py   ->  cofold_test.json, cofold_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
F = json.load(open(os.path.join(HERE, "cofold_features.json"))); P = list(W.cases); IND = set(json.load(open(os.path.join(HERE, "independent_networks.json"))))
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
allr = [x for p in P for x in W.cases[p]["I"]]
def order(fn, want):
    pts = [(math.log(x["s"]), fn(x)) for x in allr]; mx = sum(a for a, _ in pts) / len(pts); my = sum(b for _, b in pts) / len(pts); b1 = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts); r1 = []; r2 = []
    for p in P:
        I = W.cases[p]["I"]; a = spearman([fn(x) for x in I], [x["step"] for x in I]); b = spearman([fn(x) - (my + b1 * (math.log(x["s"]) - mx)) for x in I], [x["step"] for x in I]); r1 += [a] if a is not None else []; r2 += [b] if b is not None else []
    f = lambda r: dict(median=st.median(r), as_predicted=sum(v * want > 1e-12 for v in r), opposite=sum(v * want < -1e-12 for v in r), sign_test_two_sided_p=sign(sum(v * want > 1e-12 for v in r), sum(v * want < -1e-12 for v in r)))
    return dict(as_it_is=f(r1), beyond_size=f(r2))
show = lambda o: f"median {o['as_it_is']['median']:+.2f}, as predicted {o['as_it_is']['as_predicted']} / opposite {o['as_it_is']['opposite']} (p {o['as_it_is']['sign_test_two_sided_p']:.2f});  beyond size {o['beyond_size']['median']:+.2f}, {o['beyond_size']['as_predicted']} / {o['beyond_size']['opposite']} (p {o['beyond_size']['sign_test_two_sided_p']:.2f})"
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}
    lock = [x for x in allr if x["q"]["pair_free"] == 0]; free = [x for x in allr if x["q"]["pair_free"] > 0]; rep = lambda p, x: any(set(t) == {x["a"], x["b"]} for t in W.cases[p]["sets"])
    nl = sum(rep(p, x) for p in P for x in W.cases[p]["I"] if x["q"]["pair_free"] == 0); nf = sum(rep(p, x) for p in P for x in W.cases[p]["I"] if x["q"]["pair_free"] > 0)
    out(f"(1) interlocked pairs: {len(lock)} of {len(allr)} interfaces, in {sum(any(x['q']['pair_free'] == 0 for x in W.cases[p]['I']) for p in P)} of {len(P)} complexes; median pair_free of the others {st.median(x['q']['pair_free'] for x in free):.2f}")
    out(f"    median buried surface: interlocked {st.median(x['s'] for x in lock):.0f} A^2, others {st.median(x['s'] for x in free):.0f} A^2")
    out(f"    the pair is itself a reported subcomplex: {nl} of {len(lock)} interlocked pairs ({100 * nl / max(1, len(lock)):.0f}%), {nf} of {len(free)} others ({100 * nf / len(free):.0f}%)")
    o = order(lambda x: x["q"]["pair_free"], 1); res["pair_free against the closing step"] = o; out("    pair_free against the closing step (positive predicted): " + show(o))
    res["interlocked"] = dict(interlocked=len(lock), interfaces=len(allr), reported_pairs_interlocked=nl, reported_pairs_others=nf, others=len(free))
    out(f"    reported subcomplexes recovered of 66 (21 + 4), buried surface -> interlocked pairs joined first"); res["joined first"] = {}
    for m in W.METHODS:
        t = [[0.0, 0.0], [0.0, 0.0]]
        for p in P:
            c = W.cases[p]
            for k, E in enumerate(([(x["a"], x["b"], x["s"]) for x in c["I"]], [(x["a"], x["b"], x["s"] * (100.0 if x["q"]["pair_free"] == 0 else 1.0)) for x in c["I"]])):
                ts = CT.trees(m, c["ch"], E); t[k][p in IND] += sum(c["score"](tr) for tr in ts) / len(ts)
        res["joined first"][m] = t; out(f"      {m:22s} {sum(t[0]):.1f} ({t[0][0]:.1f} + {t[0][1]:.1f}) -> {sum(t[1]):.1f} ({t[1][0]:.1f} + {t[1][1]:.1f})")
    out("\n(2) position of the interface along the chain (0 = N-terminus) against the closing step (positive predicted: early interfaces nearer the N-terminus)")
    for label, fn in (("mean of the two chains", lambda x: (x["q"]["pos_a"] + x["q"]["pos_b"]) / 2), ("the chain where it lies nearer the N-terminus", lambda x: min(x["q"]["pos_a"], x["q"]["pos_b"]))):
        o = order(fn, 1); res["position, " + label] = o; out(f"    {label}: " + show(o))
    rs = []; per = {}
    for p in P:
        c = W.cases[p]
        for ch in c["ch"]:
            I = [(x["q"]["pos_a"] if x["a"] == ch else x["q"]["pos_b"], x["step"]) for x in c["I"] if ch in (x["a"], x["b"])]
            if len(I) >= 3:
                r = spearman([u for u, _ in I], [v for _, v in I])
                if r is not None: rs.append(r); per.setdefault(p, []).append(r)
    up = sum(v > 1e-12 for v in rs); dn = sum(v < -1e-12 for v in rs); cm = [st.median(v) for v in per.values()]; cu = sum(v > 1e-12 for v in cm); cd = sum(v < -1e-12 for v in cm)
    res["position, chain by chain"] = dict(chains=len(rs), as_predicted=up, opposite=dn, median=st.median(rs), complexes_as_predicted=cu, complexes_opposite=cd, sign_test_over_complexes=sign(cu, cd))
    out(f"    chain by chain ({len(rs)} chains with three or more interfaces of different steps): as predicted in {up} chains, opposite in {dn}; median {st.median(rs):+.2f}; by complex (median over its chains) {cu} / {cd} (p {sign(cu, cd):.2f})")
    pa = [x["q"]["pos_a"] for x in allr] + [x["q"]["pos_b"] for x in allr]; res["position overall"] = st.median(pa); out(f"    median position of an interface along its chain: {st.median(pa):.2f}")
    json.dump(res, open(os.path.join(HERE, "cofold_test.json"), "w"), indent=1); open(os.path.join(HERE, "cofold_test.txt"), "w").write("\n".join(L) + "\n")
