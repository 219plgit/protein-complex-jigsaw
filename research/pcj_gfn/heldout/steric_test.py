"""A picture of binding put to the test: an interface is held by a few bonds spread over it (hydrogen bonds and van der Waals contacts
at their own distances), and the rest of it must avoid steric hindrance.

On the 195 interfaces of the 25 complexes with reported subcomplexes (steric_features.json):
(1) the picture itself: how many hydrogen bonds an interface has beside its van der Waals contacts, how far they are spread over the
    interface region (radius of gyration of the bonds over that of the region; 1 = spread over all of it), and how many pairs are
    closer than a van der Waals contact allows (non-polar pairs within 3.3 A and within 3.0 A);
(2) early against late interfaces, written before the calculation: interfaces that close early have fewer strained pairs for their
    contacts, and their hydrogen bonds are spread more widely.  For each measure: ratio of the medians of early and late interfaces
    per complex, complexes above/below 1, Wilcoxon test, and the Spearman correlation with the closing step within each complex, as
    it is and beyond size (minus the line on the logarithm of buried surface).

  python3 steric_test.py   ->  steric_test.json, steric_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman
from scipy.stats import wilcoxon
F = json.load(open(os.path.join(HERE, "steric_features.json"))); P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
allr = [x for p in P for x in W.cases[p]["I"]]
M = {"hydrogen bonds per 100 contacts": lambda x: 100.0 * x["q"]["hbonds"] / max(1, x["q"]["contacts"]),
     "strained pairs (< 3.3 A) per 100 contacts": lambda x: 100.0 * x["q"]["close_33"] / max(1, x["q"]["contacts"]),
     "strained pairs (< 3.0 A) per 100 contacts": lambda x: 100.0 * x["q"]["close_30"] / max(1, x["q"]["contacts"]),
     "strained pairs (< 3.3 A) per hydrogen bond": lambda x: x["q"]["close_33"] / x["q"]["hbonds"] if x["q"]["hbonds"] else None,
     "spread of the hydrogen bonds": lambda x: x["q"]["hbond_rg"] / x["q"]["region_rg"] if x["q"]["hbonds"] >= 3 else None,
     "spread of the contacts": lambda x: x["q"]["contact_rg"] / x["q"]["region_rg"] if x["q"]["contacts"] >= 3 else None,
     "distance to the nearest other hydrogen bond (A)": lambda x: x["q"]["hbond_nn"] if x["q"]["hbonds"] >= 3 else None,
     "contacts per atom of the region": lambda x: x["q"]["contacts"] / max(1, x["q"]["region_atoms"])}
def stat(fn, beyond=False):
    if beyond:
        pts = [(math.log(x["s"]), fn(x)) for x in allr if fn(x) is not None]; mx = sum(a for a, _ in pts) / len(pts); my = sum(b for _, b in pts) / len(pts)
        b1 = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts); g = lambda x: None if fn(x) is None else fn(x) - (my + b1 * (math.log(x["s"]) - mx))
    else: g = fn
    ratio = []; rs = []
    for p in P:
        I = [x for x in W.cases[p]["I"] if g(x) is not None]
        if len(I) < 3: continue
        top = max(x["step"] for x in W.cases[p]["I"]); A = [fn(x) for x in I if x["step"] < top]; B = [fn(x) for x in I if x["step"] == top]
        if A and B and st.median(A) > 0 and st.median(B) > 0: ratio.append(st.median(A) / st.median(B))
        c = spearman([g(x) for x in I], [x["step"] for x in I]); rs += [c] if c is not None else []
    rs.sort(); logs = [math.log(v) for v in ratio]; wp = float(wilcoxon(logs).pvalue) if len(logs) > 5 and any(abs(v) > 1e-12 for v in logs) else float("nan")
    return dict(complexes=len(ratio), ratio=st.median(ratio) if ratio else float("nan"), up=sum(v > 1 for v in ratio), down=sum(v < 1 for v in ratio), wilcoxon_p=wp, spearman=rs[len(rs) // 2], negative=sum(c < -1e-12 for c in rs), positive=sum(c > 1e-12 for c in rs))
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {"picture": {}, "early against late": {}}; q = [x["q"] for x in allr]; md = lambda v: st.median(v)
    pic = dict(hydrogen_bonds=md([x["hbonds"] for x in q]), contacts=md([x["contacts"] for x in q]), bonds_per_100_contacts=md([M["hydrogen bonds per 100 contacts"](x) for x in allr]),
               residue_pairs_with_bonds=md([x["hbond_residue_pairs"] for x in q]), interfaces_without_hydrogen_bonds=sum(x["hbonds"] == 0 for x in q),
               spread_of_bonds=md([v for v in (M["spread of the hydrogen bonds"](x) for x in allr) if v is not None]), spread_of_contacts=md([v for v in (M["spread of the contacts"](x) for x in allr) if v is not None]),
               nearest_bond=md([v for v in (M["distance to the nearest other hydrogen bond (A)"](x) for x in allr) if v is not None]), strained_33=md([x["close_33"] for x in q]), strained_30=md([x["close_30"] for x in q]),
               interfaces_without_pairs_below_30=sum(x["close_30"] == 0 for x in q), strained_33_per_100_contacts=md([M["strained pairs (< 3.3 A) per 100 contacts"](x) for x in allr]))
    res["picture"] = pic; out(f"(1) {len(allr)} interfaces: median of {pic['hydrogen_bonds']} hydrogen bonds (between {pic['residue_pairs_with_bonds']} residue pairs) beside {pic['contacts']} van der Waals contacts, {pic['bonds_per_100_contacts']:.1f} bonds per 100 contacts; {pic['interfaces_without_hydrogen_bonds']} interfaces have none")
    out(f"    spread over the interface region: hydrogen bonds {pic['spread_of_bonds']:.2f}, contacts {pic['spread_of_contacts']:.2f} (1 = over all of it); a hydrogen bond lies a median of {pic['nearest_bond']:.1f} A from the nearest other")
    out(f"    strained pairs: median {pic['strained_33']} within 3.3 A ({pic['strained_33_per_100_contacts']:.1f} per 100 contacts) and {pic['strained_30']} within 3.0 A; {pic['interfaces_without_pairs_below_30']} interfaces have none within 3.0 A")
    out(f"\n(2) early against late\n{'measure':50s} | {'early/late':>10s} {'up/down':>8s} {'Wilcoxon':>9s} {'Spearman':>9s} {'neg/pos':>8s} | beyond size: {'Spearman':>9s} {'neg/pos':>8s}")
    for k, fn in M.items():
        a = stat(fn); b = stat(fn, True); res["early against late"][k] = dict(as_it_is=a, beyond_size=b)
        out(f"{k:50s} | {a['ratio']:10.2f} {a['up']:4d}/{a['down']:<3d} {a['wilcoxon_p']:9.3f} {a['spearman']:9.2f} {a['negative']:4d}/{a['positive']:<3d} | {'':13s}{b['spearman']:9.2f} {b['negative']:4d}/{b['positive']:<3d}")
    json.dump(res, open(os.path.join(HERE, "steric_test.json"), "w"), indent=1); open(os.path.join(HERE, "steric_test.txt"), "w").write("\n".join(L) + "\n")
