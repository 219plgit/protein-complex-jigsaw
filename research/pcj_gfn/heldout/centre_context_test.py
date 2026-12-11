"""Two questions on the 195 interfaces of the 25 complexes with reported subcomplexes (centre_context_features.json).

(1) Is the most important bonding at the centre of the interface?  The position of the hydrogen bonds, of the carbon-carbon contacts
    and of the residues that make most contacts, relative to the centre (below 1 = nearer the centre than the contacts on average),
    with a sign test over the interfaces; and whether interfaces that close early differ from late ones (Spearman correlation with the
    closing step within each complex, as it is and beyond size).
(2) Does the bond between two chains depend on a third?  In a finished structure this shows as residues that one interface shares
    with another, and as buried surface that the pairs do not add up to.  The share of the residues of an interface that also touch a
    third chain; for connected triples of chains, the surface the three bury together against the sum of the pairs; and whether
    interfaces that share more close earlier or later.

  python3 centre_context_test.py   ->  centre_context_test.json, centre_context_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman, sign
F = json.load(open(os.path.join(HERE, "centre_context_features.json"))); P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]["interfaces"]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
allr = [x for p in P for x in W.cases[p]["I"]]
def order(k):
    pts = [(math.log(x["s"]), x["q"][k]) for x in allr if x["q"].get(k) is not None]; mx = sum(a for a, _ in pts) / len(pts); my = sum(b for _, b in pts) / len(pts); b1 = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts); r1 = []; r2 = []
    for p in P:
        I = [x for x in W.cases[p]["I"] if x["q"].get(k) is not None]
        if len(I) < 3: continue
        a = spearman([x["q"][k] for x in I], [x["step"] for x in I]); b = spearman([x["q"][k] - (my + b1 * (math.log(x["s"]) - mx)) for x in I], [x["step"] for x in I]); r1 += [a] if a is not None else []; r2 += [b] if b is not None else []
    r1.sort(); r2.sort(); n = lambda r: (sum(v < -1e-12 for v in r), sum(v > 1e-12 for v in r)); return dict(spearman=r1[len(r1) // 2], early_late=n(r1), p=sign(*n(r1)), beyond_spearman=r2[len(r2) // 2], beyond_early_late=n(r2), beyond_p=sign(*n(r2)))
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {"centre": {}, "context": {}}
    out(f"(1) position relative to the centre (1 = as the contacts on average)\n{'':44s} {'median':>7s} {'nearer centre / further':>24s} {'sign test p':>12s}   with closing step: {'Spearman':>9s} {'neg/pos':>8s}   beyond size {'Spearman':>9s} {'neg/pos':>8s} {'p':>6s}")
    for k, label in (("r_hbonds", "hydrogen bonds"), ("r_carbon", "carbon-carbon contacts"), ("r_polar_carbon", "contacts of a polar and a carbon atom"), ("r_hot_spot", "Trp, Tyr and Arg residues"), ("r_apolar_res", "apolar residues"), ("r_charged_res", "charged residues")):
        v = [x["q"][k] for x in allr if x["q"].get(k) is not None]; lo = sum(u < 1 for u in v); hi = sum(u > 1 for u in v); o = order(k); res["centre"][label] = dict(median=st.median(v), nearer=lo, further=hi, sign_test_two_sided_p=sign(lo, hi), order=o)
        out(f"{label:44s} {st.median(v):7.2f} {lo:12d} / {hi:<9d} {sign(lo, hi):12.2g}   {'':18s} {o['spearman']:9.2f} {o['early_late'][0]:4d}/{o['early_late'][1]:<3d}   {'':11s} {o['beyond_spearman']:9.2f} {o['beyond_early_late'][0]:4d}/{o['beyond_early_late'][1]:<3d} {o['beyond_p']:6.2f}")
    v = [x["q"]["residue_centre"] for x in allr if x["q"].get("residue_centre") is not None]; lo = sum(u < 0 for u in v); hi = sum(u > 0 for u in v); o = order("residue_centre"); res["centre"]["contacts of a residue against its distance from the centre"] = dict(median=st.median(v), negative=lo, positive=hi, sign_test_two_sided_p=sign(lo, hi), order=o)
    out(f"contacts a residue makes against its distance from the centre: median correlation {st.median(v):.2f}; negative (central residues make more) in {lo} interfaces, positive in {hi}; sign test p = {sign(lo, hi):.2g}")
    v = [x["q"]["central_share"] for x in allr if x["q"].get("central_share") is not None]; o = order("central_share"); res["centre"]["central share"] = dict(median=st.median(v), order=o)
    out(f"share of the contacts within the root-mean-square radius: median {st.median(v):.2f} (0.50 for an even disc); with closing step {o['spearman']:.2f}, {o['early_late'][0]}/{o['early_late'][1]}; beyond size {o['beyond_spearman']:.2f}, {o['beyond_early_late'][0]}/{o['beyond_early_late'][1]} (p {o['beyond_p']:.2f})")
    v = [x["q"]["shared_fraction"] for x in allr]; o = order("shared_fraction"); zero = sum(u == 0 for u in v); res["context"]["shared residues"] = dict(median=st.median(v), none=zero, over_a_quarter=sum(u > 0.25 for u in v), order=o)
    out(f"\n(2) share of the residues of an interface that also touch a third chain: median {st.median(v):.2f}; none in {zero} of {len(v)} interfaces, more than a quarter in {sum(u > 0.25 for u in v)}")
    out(f"    with closing step: Spearman {o['spearman']:.2f}, closes early/late in {o['early_late'][0]}/{o['early_late'][1]} complexes (p {o['p']:.2f}); beyond size {o['beyond_spearman']:.2f}, {o['beyond_early_late'][0]}/{o['beyond_early_late'][1]} (p {o['beyond_p']:.2f})")
    T = [t for p in P for t in F[p]["triples"] if t["pair_sum"] > 0]; d = [(t["buried_three"] - t["pair_sum"]) / t["pair_sum"] for t in T]; res["context"]["triples"] = dict(triples=len(T), median=st.median(d), below_minus_5pc=sum(u < -0.05 for u in d), above_plus_5pc=sum(u > 0.05 for u in d), minimum=min(d), maximum=max(d))
    out(f"    {len(T)} connected triples of chains: the three bury together a median of {100 * st.median(d):+.1f}% against the sum of their pairs (range {100 * min(d):+.0f}% to {100 * max(d):+.0f}%); more than 5% less in {sum(u < -0.05 for u in d)}, more than 5% more in {sum(u > 0.05 for u in d)}")
    json.dump(res, open(os.path.join(HERE, "centre_context_test.json"), "w"), indent=1); open(os.path.join(HERE, "centre_context_test.txt"), "w").write("\n".join(L) + "\n")
