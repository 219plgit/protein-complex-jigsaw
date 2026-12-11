"""The importance-weighted descriptor score on the benchmark of Peterson et al. (2018), the 21 complexes and 52 reported
subcomplexes of benchmark_test.py, beside buried surface alone.

importance_weighted_test.py reports the totals over all 25 complexes with reported subcomplexes (66 subcomplexes: the 21 of
Peterson et al. and the 4 of Marsh et al.).  The comparison with existing methods in the article is made on the 21 alone, so the
same quantities are reported here for that set: the importances of the descriptors are computed from the other 24 complexes, as
there, and each complex is then scored with them, so no complex contributes to its own score.

  python3 weighted_benchmark21_test.py   ->  weighted_benchmark21_test.json, weighted_benchmark21_test.txt"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
bsa = json.load(open(os.path.join(HERE, "bsa_tables.json")))
P = list(W.cases); PET = [p for p in P if p in bsa]                      # the 21 complexes of Peterson et al.
mean = lambda m, ch, E, sc: (lambda ts: sum(sc(t) for t in ts) / len(ts))(CT.trees(m, ch, E))

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]
    tot = {(m, w): 0.0 for m in W.METHODS for w in ("buried surface", "weighted, left out")}; per = {}
    for p in PET:
        c = W.cases[p]; line, imp = W.learn([q for q in P if q != p])
        for w, E in (("buried surface", c["E"]), ("weighted, left out", W.scored(c["I"], line, imp))):
            for m in W.METHODS: r = mean(m, c["ch"], E, c["score"]); tot[(m, w)] += r; per[(p, m, w)] = r
    n = sum(W.cases[p]["n"] for p in PET)
    out(f"{len(PET)} complexes of Peterson et al., reported subcomplexes recovered of {n}")
    out(f"{'':24s}" + "".join(f"{m:>22s}" for m in W.METHODS))
    for w in ("buried surface", "weighted, left out"): out(f"{w:24s}" + "".join(f"{tot[(m, w)]:>22.2f}" for m in W.METHODS))
    res = {"complexes": PET, "reported": n,
           "totals": {w: {m: tot[(m, w)] for m in W.METHODS} for w in ("buried surface", "weighted, left out")}}
    for m in W.METHODS:
        b = sum(per[(p, m, "weighted, left out")] > per[(p, m, "buried surface")] + 1e-9 for p in PET)
        wo = sum(per[(p, m, "weighted, left out")] < per[(p, m, "buried surface")] - 1e-9 for p in PET)
        res.setdefault("left out against buried surface", {})[m] = dict(better=b, worse=wo)
        out(f"  {m}: complexes better {b}, worse {wo}")
    out("\nper complex, PCJ with time (buried surface -> weighted, left out)")
    for p in PET: out(f"  {p:6s} {per[(p, 'PCJ with time', 'buried surface')]:5.2f} -> {per[(p, 'PCJ with time', 'weighted, left out')]:5.2f}   of {W.cases[p]['n']}")
    res["per_complex"] = {f"{p}|{m}|{w}": v for (p, m, w), v in per.items()}
    json.dump(res, open(os.path.join(HERE, "weighted_benchmark21_test.json"), "w"), indent=1)
    open(os.path.join(HERE, "weighted_benchmark21_test.txt"), "w").write("\n".join(L) + "\n")
