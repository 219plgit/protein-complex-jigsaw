"""Does the geometry of the finished complex say which chains must arrive early?

A chain that the others enclose cannot be added once they are in place, so steric hindrance during assembly orders the chains.
Measures of enclosure in the finished complex (enclosure_features.json): the share of directions along which the backbone of the
chain can leave in a straight line (free directions), and the share of its surface that the other chains cover (buried fraction).
Written before the calculation:
(1) in the 25 complexes with reported subcomplexes, chains with fewer free directions and a larger buried fraction arrive earlier.
    Arrival step of a chain: the size of the smallest reported subcomplex that contains it (the whole complex if none does).
    Per complex, the Spearman correlation of each measure with the arrival step; over the complexes, signs, sign test and median.
(2) in the 20S proteasome of ten species, the alpha subunits (first ring) are more enclosed than the beta subunits within their own
    half; in the complete particle the beta rings are the enclosed ones, since the two halves join after each is built.

  python3 enclosure_test.py   ->  enclosure_test.json, enclosure_test.txt"""
import os, sys, json, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman, sign
F = json.load(open(os.path.join(HERE, "enclosure_features.json")))
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}
    allv = [v["free_directions"] for p in W.cases for v in F[p].values()]; lock = sum(v == 0 for v in allv)
    out(f"(1) {len(W.cases)} complexes, {len(allv)} chains.  Free directions: median {st.median(allv):.2f}; {lock} chains have none (locked in by the others)")
    out(f"{'measure':20s} {'predicted sign':>15s} {'as predicted':>13s} {'opposite':>9s} {'sign test p':>12s} {'median':>8s}"); res["25 complexes"] = {}
    for k, want in (("free_directions", 1), ("buried_fraction", -1)):
        rs = {}
        for p, c in W.cases.items():
            step = {x: min([len(t) for t in c["sets"] if x in t] or [len(c["ch"])]) for x in c["ch"]}; r = spearman([F[p][x][k] for x in c["ch"]], [step[x] for x in c["ch"]])
            if r is not None: rs[p] = r
        ok = sum(v * want > 1e-12 for v in rs.values()); no = sum(v * want < -1e-12 for v in rs.values()); res["25 complexes"][k] = dict(per_complex=rs, as_predicted=ok, opposite=no, sign_test_two_sided_p=sign(ok, no), median=st.median(rs.values()))
        out(f"{k:20s} {'positive' if want > 0 else 'negative':>15s} {ok:13d} {no:9d} {sign(ok, no):12.4f} {st.median(rs.values()):8.2f}")
    # is the buried fraction more than the amount of interface?  the buried surface of a chain (sum over its interfaces), and the fraction beyond it
    import math
    pts = [(math.log(sum(x["s"] for x in c["I"] if ch in (x["a"], x["b"])) + 1.0), F[p][ch]["buried_fraction"]) for p, c in W.cases.items() for ch in c["ch"]]; mx = sum(u for u, _ in pts) / len(pts); my = sum(v for _, v in pts) / len(pts); b1 = sum((u - mx) * (v - my) for u, v in pts) / sum((u - mx) ** 2 for u, _ in pts)
    for label, fn in (("buried surface (A^2)", lambda p, c, ch: sum(x["s"] for x in c["I"] if ch in (x["a"], x["b"]))), ("fraction beyond surface", lambda p, c, ch: F[p][ch]["buried_fraction"] - (my + b1 * (math.log(sum(x["s"] for x in c["I"] if ch in (x["a"], x["b"])) + 1.0) - mx))),
                      ("chain length", lambda p, c, ch: F[p][ch].get("residues", 0))):
        if label == "chain length": continue
        rs = {}
        for p, c in W.cases.items():
            step = {x: min([len(t) for t in c["sets"] if x in t] or [len(c["ch"])]) for x in c["ch"]}; r = spearman([fn(p, c, x) for x in c["ch"]], [step[x] for x in c["ch"]])
            if r is not None: rs[p] = r
        ok = sum(v < -1e-12 for v in rs.values()); no = sum(v > 1e-12 for v in rs.values()); res["25 complexes"][label] = dict(as_predicted=ok, opposite=no, sign_test_two_sided_p=sign(ok, no), median=st.median(rs.values()))
        out(f"{label:24s} {'negative':>11s} {ok:13d} {no:9d} {sign(ok, no):12.4f} {st.median(rs.values()):8.2f}")
    lockstep = [(p, x, min([len(t) for t in c["sets"] if x in t] or [len(c["ch"])]), len(c["ch"])) for p, c in W.cases.items() for x in c["ch"] if F[p][x]["free_directions"] == 0]
    last = sum(s == n for _, _, s, n in lockstep); res["locked chains"] = dict(chains=len(lockstep), arriving_with_the_last_step=last); out(f"locked chains: {len(lockstep)}; of these {last} arrive only with the last step (no reported subcomplex holds them)")
    out(f"\n(2) 20S proteasome: median free directions and buried fraction of the alpha and of the beta subunits\n{'entry':6s} {'in own half: alpha':>19s} {'beta':>6s}   {'complete: alpha':>16s} {'beta':>6s}   {'buried: alpha':>14s} {'beta':>6s}   {'in half: alpha':>8s} {'beta':>6s}"); res["proteasome"] = {}; h = c2 = 0
    for name, row in F.items():
        if not name.startswith("proteasome "): continue
        a = [v for v in row.values() if v["ring"] in (0, 3)]; b = [v for v in row.values() if v["ring"] in (1, 2)]; m = lambda g, k: st.median(v[k] for v in g)
        r = dict(half_alpha=m(a, "free_directions_in_half"), half_beta=m(b, "free_directions_in_half"), complete_alpha=m(a, "free_directions"), complete_beta=m(b, "free_directions"), buried_alpha=m(a, "buried_fraction"), buried_beta=m(b, "buried_fraction"), buried_half_alpha=m(a, "buried_fraction_in_half"), buried_half_beta=m(b, "buried_fraction_in_half"))
        res["proteasome"][name[11:]] = r; h += r["buried_half_alpha"] > r["buried_half_beta"]; c2 += r["buried_beta"] > r["buried_alpha"]
        out(f"{name[11:]:6s} {r['half_alpha']:19.2f} {r['half_beta']:6.2f}   {r['complete_alpha']:16.2f} {r['complete_beta']:6.2f}   {r['buried_alpha']:14.2f} {r['buried_beta']:6.2f}   {r['buried_half_alpha']:8.2f} {r['buried_half_beta']:6.2f}")
    n = len(res["proteasome"]); res["proteasome summary"] = dict(species=n, alpha_more_enclosed_in_half=h, beta_more_enclosed_in_complete=c2)
    out(f"by buried fraction, alpha more enclosed than beta within the half: {h} of {n} species;  beta more enclosed than alpha in the complete particle: {c2} of {n}")
    json.dump(res, open(os.path.join(HERE, "enclosure_test.json"), "w"), indent=1); open(os.path.join(HERE, "enclosure_test.txt"), "w").write("\n".join(L) + "\n")
