"""Bonds in patches and resilience to mutation, tested against the order of assembly.

If a complex has to survive substitutions, an interface should not rest on one residue or one patch of bonds.  On the 195 interfaces of
the 25 complexes with reported subcomplexes (patch_features.json):
(1) the picture: number of patches of hydrogen bonds and of contacts, the share in the largest patch, the share of the contacts made
    by the residue that makes most and by the three that make most, and the effective number of residues that carry the contacts;
(2) written before the calculation: interfaces that close early are the more resilient, that is, they have more patches of hydrogen
    bonds, a smaller share in the largest patch and in the top residue, and more effective residues, also beyond size.  For each
    measure: early against late (ratio of medians per complex, complexes above/below 1, Wilcoxon), and the Spearman correlation with
    the closing step within each complex, as it is and beyond size;
(3) the same correlations beyond size in the 20S proteasome of ten species (steps as in proteasome_depth_test.py), with the size
    lines of the 25 complexes.

  python3 patch_test.py   ->  patch_test.json, patch_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W
from early_strong_test import spearman, sign
from scipy.stats import wilcoxon
F = json.load(open(os.path.join(HERE, "patch_features.json"))); P = list(W.cases)
for p in P:
    f = {frozenset((x["a"], x["b"])): x for x in F[p]}
    for x in W.cases[p]["I"]: x["q"] = f[frozenset((x["a"], x["b"]))]
allr = [x for p in P for x in W.cases[p]["I"]]
M = {"patches of hydrogen bonds": (lambda q: q["hbond_patches"] if q.get("hbonds", 0) >= 1 else None, -1), "share of the bonds in the largest patch": (lambda q: q["largest_hbond_patch"] if q.get("hbonds", 0) >= 3 else None, 1),
     "patches of contacts": (lambda q: q["contact_patches"], -1), "share of the contacts in the largest patch": (lambda q: q["largest_contact_patch"], 1),
     "share of the contacts made by the top residue": (lambda q: q["top_residue"], 1), "share made by the top three residues": (lambda q: q["top3_residues"], 1), "effective number of residues": (lambda q: q["effective_residues"], -1)}
def line(fn):
    pts = [(math.log(x["s"]), fn(x["q"])) for x in allr if x["q"].get("contacts") and fn(x["q"]) is not None]; mx = sum(a for a, _ in pts) / len(pts); my = sum(b for _, b in pts) / len(pts)
    return mx, my, sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {"picture": {}, "early against late": {}, "proteasome": {}}; q = [x["q"] for x in allr if x["q"].get("contacts")]; md = st.median
    hb3 = [x for x in q if x["hbonds"] >= 3]
    pic = dict(hbond_patches=md(x["hbond_patches"] for x in q), largest_hbond_patch=md(x["largest_hbond_patch"] for x in hb3), one_patch_only=sum(x["hbond_patches"] == 1 for x in hb3), with_three_bonds=len(hb3), contact_patches=md(x["contact_patches"] for x in q),
               largest_contact_patch=md(x["largest_contact_patch"] for x in q), residues=md(x["residues"] for x in q), top_residue=md(x["top_residue"] for x in q), top3=md(x["top3_residues"] for x in q), effective=md(x["effective_residues"] for x in q))
    res["picture"] = pic
    out(f"(1) hydrogen bonds: median {pic['hbond_patches']} patches; the largest holds {100 * pic['largest_hbond_patch']:.0f}% of the bonds; {pic['one_patch_only']} of the {pic['with_three_bonds']} interfaces with three or more bonds have them in one patch")
    out(f"    contacts: median {pic['contact_patches']} patch(es), the largest holding {100 * pic['largest_contact_patch']:.0f}%; {pic['residues']} residues in contact, the top residue makes {100 * pic['top_residue']:.0f}% of the contacts, the top three {100 * pic['top3']:.0f}%; effective number of residues {pic['effective']:.0f}")
    out(f"\n(2) early against late (25 complexes)\n{'measure':46s} | {'early/late':>10s} {'up/down':>8s} {'Wilcoxon':>9s} | {'Spearman':>9s} {'neg/pos':>8s} | beyond size {'Spearman':>9s} {'neg/pos':>8s} {'sign p':>7s} {'as predicted':>13s}")
    for k, (fn, want) in M.items():
        mx, my, b1 = line(fn); g = lambda x: None if fn(x["q"]) is None else fn(x["q"]) - (my + b1 * (math.log(x["s"]) - mx)); ratio = []; r1 = []; r2 = []
        for p in P:
            I = [x for x in W.cases[p]["I"] if x["q"].get("contacts") and fn(x["q"]) is not None]
            if len(I) < 3: continue
            top = max(x["step"] for x in W.cases[p]["I"]); A = [fn(x["q"]) for x in I if x["step"] < top]; B = [fn(x["q"]) for x in I if x["step"] == top]
            if A and B and st.median(A) > 0 and st.median(B) > 0: ratio.append(st.median(A) / st.median(B))
            a = spearman([fn(x["q"]) for x in I], [x["step"] for x in I]); b = spearman([g(x) for x in I], [x["step"] for x in I]); r1 += [a] if a is not None else []; r2 += [b] if b is not None else []
        r1.sort(); r2.sort(); logs = [math.log(v) for v in ratio]; wp = float(wilcoxon(logs).pvalue) if len(logs) > 5 and any(abs(v) > 1e-12 for v in logs) else float("nan"); ok = sum(v * want > 1e-12 for v in r2); no = sum(v * want < -1e-12 for v in r2)
        res["early against late"][k] = dict(ratio=st.median(ratio), up=sum(v > 1 for v in ratio), down=sum(v < 1 for v in ratio), wilcoxon_p=wp, spearman=r1[len(r1) // 2], negative=sum(v < -1e-12 for v in r1), positive=sum(v > 1e-12 for v in r1),
                                            beyond_spearman=r2[len(r2) // 2], beyond_negative=sum(v < -1e-12 for v in r2), beyond_positive=sum(v > 1e-12 for v in r2), as_predicted=ok, opposite=no, sign_test_two_sided_p=sign(ok, no))
        out(f"{k:46s} | {st.median(ratio):10.2f} {sum(v > 1 for v in ratio):4d}/{sum(v < 1 for v in ratio):<3d} {wp:9.3f} | {r1[len(r1) // 2]:9.2f} {sum(v < -1e-12 for v in r1):4d}/{sum(v > 1e-12 for v in r1):<3d} | {'':11s} {r2[len(r2) // 2]:9.2f} {sum(v < -1e-12 for v in r2):4d}/{sum(v > 1e-12 for v in r2):<3d} {sign(ok, no):7.3f} {ok:6d}/{no:<3d}")
    import proteasome_depth_test as T
    out(f"\n(3) 20S proteasome of ten species, beyond size: species as predicted / opposite, median correlation with the closing step")
    for k, (fn, want) in M.items():
        mx, my, b1 = line(fn); rs = []
        for p, d in T.D.items():
            f = {frozenset((x["a"], x["b"])): x for x in F["proteasome " + p]}; I = [(x, f[frozenset((x["a"], x["b"]))]) for x in d["I"]]; I = [(x, qq) for x, qq in I if qq.get("contacts") and fn(qq) is not None]
            r = spearman([fn(qq) - (my + b1 * (math.log(x["buried_surface"]) - mx)) for x, qq in I], [x["step"] for x, qq in I])
            if r is not None: rs.append(r)
        ok = sum(v * want > 1e-12 for v in rs); no = sum(v * want < -1e-12 for v in rs); res["proteasome"][k] = dict(as_predicted=ok, opposite=no, median=st.median(rs)); out(f"{k:46s} {ok:3d} / {no:<3d} {st.median(rs):6.2f}")
    json.dump(res, open(os.path.join(HERE, "patch_test.json"), "w"), indent=1); open(os.path.join(HERE, "patch_test.txt"), "w").write("\n".join(L) + "\n")
    # (4) a measure of resilience in place of buried surface as the size of an interface
    import composition_test as CT
    ind = set(json.load(open(os.path.join(HERE, "independent_networks.json")))); out(f"\n(4) as the size of an interface: reported subcomplexes recovered of 66 (21 complexes + 4 complexes)\n{'':34s}" + "".join(f"{m:>26s}" for m in W.METHODS)); res["as the size"] = {}
    for k, fn in (("buried surface", lambda x: x["s"]), ("effective number of residues", lambda x: x["q"].get("effective_residues", 1e-6)), ("one over the share of the top residue", lambda x: 1.0 / x["q"]["top_residue"] if x["q"].get("contacts") else 1e-6),
                  ("patches of hydrogen bonds", lambda x: x["q"].get("hbond_patches", 0) + 1e-6), ("residues in contact", lambda x: x["q"].get("residues", 0) + 1e-6)):
        t = {m: [0.0, 0.0] for m in W.METHODS}
        for p in P:
            c = W.cases[p]; E = [(x["a"], x["b"], fn(x)) for x in c["I"]]
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m][p in ind] += sum(c["score"](tr) for tr in ts) / len(ts)
        res["as the size"][k] = t; out(f"{k:34s}" + "".join(f"{sum(t[m]):>12.1f} ({t[m][0]:.1f} + {t[m][1]:.1f})" for m in W.METHODS))
    json.dump(res, open(os.path.join(HERE, "patch_test.json"), "w"), indent=1); open(os.path.join(HERE, "patch_test.txt"), "w").write("\n".join(L) + "\n")
