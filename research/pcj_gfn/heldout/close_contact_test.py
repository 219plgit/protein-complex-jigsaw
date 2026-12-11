"""Close contacts by amino acid: do the residues that make the close contacts of an interface say when it closes?

Measures (close_contact_features.json), each as a share of the close contacts of the interface (atom pairs within 4 A), so that
it does not depend on the size of the interface: the share of the contacts made by each of the twenty amino acids; and by class,
the shares of contacts between two main-chain atoms, two side-chain atoms, two apolar residues, two polar or charged residues, two
aromatic residues, and of salt bridges.  Also the counts themselves, for comparison with size.
(1) Single interfaces, as in early_interfaces_test.py: in each of the 25 complexes with reported subcomplexes, the Spearman
    correlation of the measure with the closing step; complexes in which it goes with closing early and with closing late, sign
    test, median.  26 shares are tested, so a sign test below 0.05 is expected for one or two by chance; the p values are given as
    they are and with the correction of Benjamini and Hochberg.
(2) The shares that pass the correction, or failing that the three strongest, as further descriptors of the score weighted by
    importance (importance_weighted_test.py), each complex scored with importances from the other 24.

  python3 close_contact_test.py   ->  close_contact_test.json, close_contact_test.txt"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
from early_strong_test import spearman, sign
CC = json.load(open(os.path.join(HERE, "close_contact_features.json"))); AA = list(next(iter(CC.values()))[0]["by_amino_acid"]); CLASSES = ("main_main", "side_side", "apolar_apolar", "polar_polar", "aromatic_aromatic", "salt_bridges")
SHARES = ["share " + a for a in AA] + ["share " + c for c in CLASSES]
for p, c in W.cases.items():
    f = {frozenset((x["a"], x["b"])): x for x in CC[p]}
    for x in c["I"]:
        g = f[frozenset((x["a"], x["b"]))]; n = max(g["close_contacts"], 1); x["close contacts"] = g["close_contacts"]
        for a in AA: x["share " + a] = g["by_amino_acid"][a] / n
        for k in CLASSES: x["share " + k] = g[k] / n
        x["salt bridges"] = g["salt_bridges"]; x["main-chain contacts"] = g["main_main"]

if __name__ == "__main__":
    L = []; out = lambda x: (L.append(x), print(x, flush=True))[0]; res = {}; P = list(W.cases); allr = [x for p in P for x in W.cases[p]["I"]]; rows = []
    for k in ["close contacts", "salt bridges", "main-chain contacts"] + SHARES:
        rs = [c for c in (spearman([x[k] for x in W.cases[p]["I"]], [x["step"] for x in W.cases[p]["I"]]) for p in P) if c is not None]; neg = sum(c < -1e-12 for c in rs); pos = sum(c > 1e-12 for c in rs); rs.sort()
        rows.append(dict(measure=k, early=neg, late=pos, p=sign(neg, pos), median=rs[len(rs) // 2] if rs else None, with_size=spearman([x[k] for x in allr], [x["s"] for x in allr]), mean=sum(x[k] for x in allr) / len(allr)))
    sh = sorted([r for r in rows if r["measure"] in SHARES], key=lambda r: r["p"]); m = len(sh)
    for i, r in enumerate(sh): r["p_corrected"] = min(1.0, min(sh[j]["p"] * m / (j + 1) for j in range(i, m)))
    out(f"{len(P)} complexes, {len(allr)} interfaces.  early = complexes in which the measure goes with closing early")
    out(f"{'measure':28s} {'mean':>7s} {'early':>6s} {'late':>5s} {'p':>8s} {'corrected':>10s} {'median':>7s} {'with size':>10s}")
    for r in rows[:3] + sh: out(f"{r['measure']:28s} {r['mean']:7.3f} {r['early']:6d} {r['late']:5d} {r['p']:8.4f} {r.get('p_corrected', float('nan')):10.3f} {r['median']:7.2f} {r['with_size']:10.2f}")
    res["single interfaces"] = rows; passed = [r["measure"] for r in sh if r["p_corrected"] < 0.05]; chosen = passed or [r["measure"] for r in sh[:3]]; res["pass_the_correction"] = passed; res["used_as_descriptors"] = chosen
    def loo(desc):
        keep = W.DESC; W.DESC = desc; t = {mm: 0.0 for mm in W.METHODS}
        for p in P:
            c = W.cases[p]; line, imp = W.learn([q for q in P if q != p]); E = W.scored(c["I"], line, imp)
            for mm in W.METHODS: ts = CT.trees(mm, c["ch"], E); t[mm] += sum(c["score"](tr) for tr in ts) / len(ts)
        line, imp = W.learn(P); W.DESC = keep; return t, imp
    base = W.DESC; out(f"\nshares that pass the correction: {passed or 'none'}; used as descriptors: {chosen}"); out(f"score weighted by importance, each complex left out: reported subcomplexes recovered of 66"); out(f"{'descriptors':64s}" + "".join(f"{mm:>22s}" for mm in W.METHODS)); res["weighted, left out"] = {}
    for label, desc in [("size and the five earlier descriptors", base), ("size and the chosen shares", tuple(chosen)), ("size, the five earlier and the chosen shares", base + tuple(chosen))] + [("size, the five earlier and " + k, base + (k,)) for k in chosen]:
        t, imp = loo(desc); res["weighted, left out"][label] = dict(recovered=t, importance=imp); out(f"{label:64s}" + "".join(f"{t[mm]:>22.1f}" for mm in W.METHODS))
    json.dump(res, open(os.path.join(HERE, "close_contact_test.json"), "w"), indent=1); open(os.path.join(HERE, "close_contact_test.txt"), "w").write("\n".join(L) + "\n")
