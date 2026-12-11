"""When does the size of an interface decide the order of assembly, and what decides it when sizes are alike?

For each of the 25 complexes with reported subcomplexes, every pair of interfaces that close at different steps is one trial: the
earlier of the two is to be named.  Pairs are grouped by the ratio of their buried surfaces, and within each group we report the
share of pairs that each quantity orders correctly, 0.5 being a coin toss.  The direction of every quantity (whether a larger value
goes with closing earlier) is taken from the other 24 complexes, so no complex contributes to its own prediction.

Quantities: buried surface; the composition of the interface (composition_features.json, hbond_disorder_features.json); its
secondary structure (loop_features.json) and the share of hydrogen-bond-range pairs (bond_range_features.json) where those exist;
and the segments it is built of (segment_features.json), which are the runs of residues in contact along a chain.

  python3 near_ties_test.py   ->  near_ties_test.json, near_ties_test.txt"""
import sys, os, json, math, itertools, random
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman

def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else {}

LOOP, BR, SEG = load("loop_features.json"), load("bond_range_features.json"), load("segment_features.json")
P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in LOOP.get(p, [])}
    b = {frozenset((x["a"], x["b"])): x for x in BR.get(p, [])}
    g = {frozenset((x["a"], x["b"])): x for x in SEG.get(p, [])}
    for x in W.cases[p]["I"]:
        k = frozenset((x["a"], x["b"]))
        if k in f: x["structured"] = f[k]["helix"] + f[k]["strand"] - f[k]["coil"]
        if k in b: x["hb share"] = b[k]["hydrogen_bond_range"] / max(1, b[k]["hydrogen_bond_range"] + b[k]["van_der_waals"])
        if k in g:
            s = g[k]; x["segments"] = s["segments"]; x["mean run"] = s["mean_run"]; x["longest run"] = s["max_run"]
            x["segments per residue"] = s["segments"] / max(1, s["residues"]); x["longest helix"] = s["longest_helix"]
KEYS = ["s", "apolar fraction", "hot-spot fraction", "uncharged fraction", "hydrogen-bond density", "least compact chain",
        "structured", "hb share", "segments", "mean run", "longest run", "segments per residue", "longest helix"]
NAME = {"s": "buried surface"}
BUCK = [(1.0, 1.1, "within 10%"), (1.1, 1.5, "10-50%"), (1.5, 2.0, "1.5-2x"), (2.0, 1e9, "over 2x")]
binom = lambda k, n: min(1.0, 2 * sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n) if n else float("nan")
def fmt_p(p):                                  # small p-values printed with enough precision to be read
    if p != p: return "n/a"
    return "%.3f" % p if p >= 0.001 else "%.1e" % p

def direction(key, cs):
    rs = []
    for p in cs:
        I = [x for x in W.cases[p]["I"] if key in x]
        if len(I) < 3: continue
        c = spearman([x[key] for x in I], [x["step"] for x in I])
        if c is not None: rs.append(c)
    if not rs: return 0
    rs.sort(); med = rs[len(rs) // 2] if len(rs) % 2 else (rs[len(rs) // 2 - 1] + rs[len(rs) // 2]) / 2
    return -1 if med > 0 else +1

if __name__ == "__main__":
    L = []; out = lambda t: (L.append(t), print(t, flush=True))[0]
    pairs = []
    for p in P:
        for x, y in itertools.combinations(W.cases[p]["I"], 2):
            if x["step"] == y["step"]: continue
            e, l = (x, y) if x["step"] < y["step"] else (y, x)
            pairs.append((p, e, l, max(e["s"], l["s"]) / max(1e-9, min(e["s"], l["s"]))))
    out("%d pairs of interfaces that close at different steps, over %d complexes" % (len(pairs), len(P)))
    out("%-22s %7s %8s" % ("ratio of the sizes", "pairs", "share"))
    for lo, hi, name in BUCK:
        n = sum(1 for _, _, _, r in pairs if lo <= r < hi)
        out("%-22s %7d %7.1f%%" % (name, n, 100 * n / len(pairs)))
    out("\nshare of pairs ordered correctly (0.5 is a coin toss); the direction of each quantity from the other complexes")
    out("%-24s" % "" + "".join("%15s" % b[2] for b in BUCK))
    res = {}
    for key in KEYS:
        row = []
        for lo, hi, name in BUCK:
            ok = tot = 0
            for p, e, l, r in pairs:
                if not (lo <= r < hi) or key not in e or key not in l or e[key] == l[key]: continue
                d = direction(key, [q for q in P if q != p])
                if d == 0: continue
                tot += 1; ok += int((e[key] > l[key]) == (d > 0))
            row.append([ok, tot])
        if row[0][1] == 0 and sum(t for _, t in row) == 0: continue
        res[key] = row
        out("%-24s" % NAME.get(key, key) + "".join("%9.3f(%3d)" % (o / t if t else float("nan"), t) for o, t in row))
    out("\nnear ties (sizes within 10%): the pairs, and the complexes they come from")
    near = [(p, e, l) for p, e, l, r in pairs if r < BUCK[0][1]]
    out("\nthe near ties by complex: " + ", ".join("%s %d" % kv for kv in sorted(
        ((p, sum(1 for q, _, _ in near if q == p)) for p in {q for q, _, _ in near}), key=lambda kv: -kv[1])))
    out("  %-22s %13s %10s %18s %10s %14s" % ("", "pairs correct", "p, pairs", "complexes", "p, sign",
                                               "95% interval"))
    def chosen(key, p, e, l):
        if key not in e or key not in l or e[key] == l[key]: return None
        d = direction(key, [q for q in P if q != p])
        return None if d == 0 else (e if (e[key] > l[key]) == (d > 0) else l)
    per_complex = {}
    for key in res:
        per = {}
        for p, e, l in near:
            c = chosen(key, p, e, l)
            if c is None: continue
            o, t = per.get(p, (0, 0)); per[p] = (o + int(c is e), t + 1)
        same = tot = 0
        for p, e, l in near:
            c, cs = chosen(key, p, e, l), chosen("s", p, e, l)
            if c is None or cs is None: continue
            tot += 1; same += int(c is cs)
        maj = sum(1 for o, t in per.values() if 2 * o > t)
        # the pairs of one complex are not independent trials: two interfaces of the same complex share its chains, its
        # resolution and its reported subcomplexes.  The binomial test over pairs is therefore an upper bound on the
        # evidence; the complexes are the independent units, so a sign test over them and an interval from resampling
        # complexes (not pairs) are reported beside it.
        decided = [p for p, (o, t) in per.items() if 2 * o != t]
        sign = binom(sum(1 for p in decided if 2 * per[p][0] > per[p][1]), len(decided))
        rng = random.Random(20261211); lo = hi = float("nan")
        if per:
            names = sorted(per); shares = []
            for _ in range(10000):
                draw = [per[names[rng.randrange(len(names))]] for _ in names]
                tot_o = sum(o for o, _ in draw); tot_t = sum(t for _, t in draw)
                if tot_t: shares.append(tot_o / tot_t)
            shares.sort(); lo, hi = shares[int(0.025 * len(shares))], shares[int(0.975 * len(shares)) - 1]
        o0, t0 = res[key][0]
        per_complex[key] = {"majority": [maj, len(per)], "as_size": [same, tot], "pairs": [o0, t0],
                            "p_pairs": binom(o0, t0), "p_sign_over_complexes": sign,
                            "bootstrap_95_over_complexes": [lo, hi],
                            "by_complex": {p: list(v) for p, v in per.items()}}
        out("  %-22s %7d of %2d %10s %6d of %2d %10s %6.2f--%.2f"
            % (NAME.get(key, key), o0, t0, fmt_p(binom(o0, t0)), maj, len(per), fmt_p(sign), lo, hi))
    out("\n  p, pairs: two-sided binomial over the pairs, which treats them as independent and is therefore optimistic.")
    out("  p, sign: two-sided sign test over the complexes, counting each complex once, for the complexes it decides.")
    out("  95% interval: 10,000 resamples of the complexes with replacement, of the share of pairs ordered correctly.")
    out("  Measures that order the pairs as buried surface does carry its decision rather than information of their own.")
    out("\nThe quantities of segment_features.json are reported only for the complexes whose structures were available when it ran.")
    json.dump({"pairs": len(pairs), "buckets": [b[2] for b in BUCK], "correct": res, "near_ties": per_complex},
              open(os.path.join(HERE, "near_ties_test.json"), "w"), indent=1)
    open(os.path.join(HERE, "near_ties_test.txt"), "w").write("\n".join(L) + "\n")
