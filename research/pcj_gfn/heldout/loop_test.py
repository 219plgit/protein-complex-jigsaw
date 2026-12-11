"""Is a coil-rich interface a late one, and does a score that counts packing and structure against flexibility order assembly better?

Reads loop_features.json (loop_features.py).  Three parts, over the complexes for which the features exist:
  (1) the coil fraction of an interface against its closing step, as it stands and with the straight line on the logarithm of its size
      removed, per complex (Spearman) and with the closing steps shuffled within each complex (permutation test);
  (2) a composite score, buried surface raised or lowered by how structured the interface is:
      score = surface * exp(w * z(helix + strand - coil)), w the importance of the descriptor (minus its median correlation with the
      closing step, as in importance_weighted_test.py, computed from the other complexes), and the same with the share of
      hydrogen-bond-range pairs subtracted as a second term (bond_ratio_test.py);
  (3) the descriptor added to the ensemble of importance_weighted_test.py, each complex read with the importances of the others.
Reported subcomplexes recovered by the three methods of benchmark_test.py, for the 21 complexes of Peterson et al. (52 subcomplexes)
and for all those available (66 over the 25).  The composite is then read on RNA polymerase II and the two half-proteasomes, which play
no part in the importances (large_test.py), as importance_weighted_test.py does for the weighted score.

  python3 loop_test.py   ->  loop_test.json, loop_test.txt"""
import sys, os, json, math, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman
LP = os.path.join(HERE, "loop_features.json")
if not os.path.exists(LP): sys.exit("loop_features.json is missing; run loop_features.py STRUCTURES_DIR first")
LOOP = json.load(open(LP)); BR = json.load(open(os.path.join(HERE, "bond_range_features.json")))
bsa = json.load(open(os.path.join(HERE, "bsa_tables.json")))
P = [p for p in W.cases if p in LOOP]; PET = [p for p in P if p in bsa]
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in LOOP[p]}; b = {frozenset((x["a"], x["b"])): x for x in BR[p]}
    for x in W.cases[p]["I"]:
        k = frozenset((x["a"], x["b"])); x["coil"] = f[k]["coil"]; x["structured"] = f[k]["helix"] + f[k]["strand"] - f[k]["coil"]
        x["hb share"] = b[k]["hydrogen_bond_range"] / max(1, b[k]["hydrogen_bond_range"] + b[k]["van_der_waals"])
mean = lambda m, ch, E, sc: (lambda ts: sum(sc(t) for t in ts) / len(ts))(CT.trees(m, ch, E))
med = lambda v: (sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2)
def zed(v):
    m = sum(v) / len(v); sd = math.sqrt(sum((u - m) ** 2 for u in v) / len(v)); return [(u - m) / sd if sd > 1e-12 else 0.0 for u in v]
def line_on_size(key, cs):
    xs = [math.log(x["s"]) for p in cs for x in W.cases[p]["I"]]; ys = [x[key] for p in cs for x in W.cases[p]["I"]]
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys); b1 = sum((u - mx) * (v - my) for u, v in zip(xs, ys)) / sum((u - mx) ** 2 for u in xs)
    return my - b1 * mx, b1

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {"complexes": P}
    out("%d complexes with secondary structure, %d of them in the benchmark of Peterson et al." % (len(P), len(PET)))
    # (1) the coil fraction against the closing step
    b0, b1 = line_on_size("coil", P); res["line_coil_on_log_size"] = {"intercept": b0, "slope": b1}
    raw, beyond = [], []
    for p in P:
        I = W.cases[p]["I"]; st = [x["step"] for x in I]
        if len(set(st)) < 2 or len(I) < 3: continue
        r1 = spearman([x["coil"] for x in I], st); r2 = spearman([x["coil"] - (b0 + b1 * math.log(x["s"])) for x in I], st)
        if r1 is not None: raw.append((p, r1))
        if r2 is not None: beyond.append((p, r2))
    out("\ncoil fraction against the closing step (positive: coil-rich interfaces close late)")
    out("%-8s %12s %16s" % ("complex", "as it stands", "beyond size"))
    for (p, r1), (_, r2) in zip(raw, beyond): out("%-8s %+12.3f %+16.3f" % (p, r1, r2))
    for name, v in (("as it stands", [r for _, r in raw]), ("beyond size", [r for _, r in beyond])):
        out("  %-13s median %+0.3f over %d complexes; positive in %d, negative in %d" % (name, med(v), len(v), sum(x > 0 for x in v), sum(x < 0 for x in v)))
        res.setdefault("coil_vs_step", {})[name] = {"median": med(v), "positive": sum(x > 0 for x in v), "negative": sum(x < 0 for x in v), "per_complex": dict(raw if name == "as it stands" else beyond)}
    random.seed(0); N = 20000; obs = med([r for _, r in beyond]); cnt = 0
    for _ in range(N):
        w = []
        for p in P:
            I = W.cases[p]["I"]; st = [x["step"] for x in I]
            if len(set(st)) < 2 or len(I) < 3: continue
            random.shuffle(st); r = spearman([x["coil"] - (b0 + b1 * math.log(x["s"])) for x in I], st)
            if r is not None: w.append(r)
        if med(w) >= obs: cnt += 1
    res["permutation_p"] = (cnt + 1) / (N + 1); out("  permutation p (steps shuffled within each complex, %d draws): %.4f" % (N, (cnt + 1) / (N + 1)))
    # (2) the composite score
    out("\ncomposite score: buried surface raised or lowered by how structured the interface is")
    out("%-34s" % "" + "".join("%26s" % m for m in W.METHODS))
    out("%-34s" % "" + "".join("%13s%13s" % ("Peterson", "all") for m in W.METHODS))
    def importance(key, cs):
        b0k, b1k = line_on_size(key, cs); rs = []
        for p in cs:
            I = W.cases[p]["I"]; r = spearman([x[key] - (b0k + b1k * math.log(x["s"])) for x in I], [x["step"] for x in I])
            if r is not None: rs.append(r)
        return -med(rs), (b0k, b1k)
    def composite(p, terms, cs):
        I = W.cases[p]["I"]; tot = [0.0] * len(I)
        for key in terms:
            w, (c0, c1) = importance(key, cs)
            for i, u in enumerate(zed([x[key] - (c0 + c1 * math.log(x["s"])) for x in I])): tot[i] += w * u
        return [(x["a"], x["b"], x["s"] * math.exp(t)) for x, t in zip(I, tot)]
    rows = {}
    for name, terms in (("buried surface alone", ()), ("surface and structure", ("structured",)),
                        ("surface, structure, hydrogen-bond share", ("structured", "hb share"))):
        q = {}
        for p in P:
            c = W.cases[p]; E = c["E"] if not terms else composite(p, terms, [x for x in P if x != p])
            for m in W.METHODS: q[(p, m)] = mean(m, c["ch"], E, c["score"])
        rows[name] = {m: {"peterson": sum(q[(p, m)] for p in PET), "all": sum(q[(p, m)] for p in P)} for m in W.METHODS}
        out("%-34s" % name + "".join("%13.2f%13.2f" % (rows[name][m]["peterson"], rows[name][m]["all"]) for m in W.METHODS))
    res["composite"] = rows
    # (3) the descriptor in the published ensemble
    BASE = ("apolar fraction", "hot-spot fraction", "uncharged fraction", "hydrogen-bond density", "least compact chain")
    out("\nthe coil fraction in the ensemble of importance_weighted_test.py, each complex read with the importances of the others")
    ens = {}
    for name, desc in (("the six, as published", BASE), ("the six and the coil fraction", BASE + ("coil",))):
        W.DESC = desc; q = {}
        for p in P:
            line, imp = W.learn([x for x in P if x != p]); c = W.cases[p]
            for m in W.METHODS: q[(p, m)] = mean(m, c["ch"], W.scored(c["I"], line, imp), c["score"])
        ens[name] = {m: {"peterson": sum(q[(p, m)] for p in PET), "all": sum(q[(p, m)] for p in P)} for m in W.METHODS}
        out("%-34s" % name + "".join("%13.2f%13.2f" % (ens[name][m]["peterson"], ens[name][m]["all"]) for m in W.METHODS))
    res["ensemble"] = ens
    # (4) the composite read on the large complexes, which play no part in the importances
    import large_test as LT
    lar = json.load(open(os.path.join(HERE, "large_networks.json")))
    out("\nthe composite on the complexes that play no part in it: reported recovered (share of triples in the known order), buried surface -> composite")
    res["large"] = {}
    for pdb, d in lar.items():
        if pdb not in LOOP: continue
        f = {frozenset((x["a"], x["b"])): x for x in LOOP[pdb]}
        b2 = {frozenset((x["a"], x["b"])): x for x in BR[pdb]} if pdb in BR else None   # the hydrogen-bond counts cover the 25 only
        ch, rep, tests, sub = LT.setup(pdb, d); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        wS, (sS0, sS1) = importance("structured", P); wH, (sH0, sH1) = importance("hb share", P)
        for sname, (sc, srep, stests) in sub.items():
            Es = [e for e in size if e[0] in sc and e[1] in sc]
            if not Es: continue
            keys = [frozenset((a, b)) for a, b, _ in Es]
            st = [f[k]["helix"] + f[k]["strand"] - f[k]["coil"] for k in keys]
            hs = [b2[k]["hydrogen_bond_range"] / max(1, b2[k]["hydrogen_bond_range"] + b2[k]["van_der_waals"]) for k in keys] if b2 else None
            zs = zed([u - (sS0 + sS1 * math.log(s)) for u, (_, _, s) in zip(st, Es)])
            zh = zed([u - (sH0 + sH1 * math.log(s)) for u, (_, _, s) in zip(hs, Es)]) if hs else [0.0] * len(Es)
            Ec = [(a, b, s * math.exp(wS * u + wH * v)) for (a, b, s), u, v in zip(Es, zs, zh)]
            test = next(iter(stests)); out("  %s %s, of %d reported%s" % (pdb, sname, len(srep), "" if b2 else " (structure term only; no hydrogen-bond counts for this complex)"))
            for m in W.METHODS:
                r = []
                for E in (Es, Ec):
                    ts = CT.trees(m, sc, E); r.append((sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200])))
                res["large"].setdefault("%s, %s" % (pdb, sname), {})[m] = r
                out("    %-22s %.2f (%.3f) -> %.2f (%.3f)" % (m, r[0][0], r[0][1], r[1][0], r[1][1]))
    json.dump(res, open(os.path.join(HERE, "loop_test.json"), "w"), indent=1)
    open(os.path.join(HERE, "loop_test.txt"), "w").write("\n".join(L) + "\n")
