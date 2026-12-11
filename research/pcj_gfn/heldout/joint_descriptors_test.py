"""Many descriptors of an interface lean one way without being significant one by one.  Taken as a whole, are they significant?

Twelve descriptors, each taken beyond size (minus its straight line on the logarithm of buried surface), on the 195 interfaces of the
25 complexes with reported subcomplexes:
  composition and chains (importance_weighted_test.py): apolar fraction, hot-spot fraction, uncharged fraction, hydrogen-bond density,
    least compact chain, roughness;
  distances, each per A^2 of buried surface: all atom pairs within 8 A; carbon-carbon pairs within 4.5 A; N/O pairs within 3.5 A;
    N/O pairs at 5-7 A; charged groups within 12 A;  and the polar share of the atom pairs at 5-10 A.
Statistic of a descriptor: the mean, over complexes, of its Spearman correlation with the closing step of the interfaces.
Null distribution: the closing steps are shuffled among the interfaces of each complex (5,000 times, fixed seed); every statistic is
recomputed on each shuffle, so the correlation between descriptors and the choice of directions are both accounted for.
(1) each descriptor alone, two-sided p;
(2) the whole set: the sum of the squared statistics of the twelve descriptors (no direction assumed);
(3) one composite: for each complex the direction of each descriptor is taken from the other 24 complexes, the descriptors are
    standardised within the complex and added with equal weight; the statistic is the mean correlation of the composite with the
    closing step; in the null distribution the directions are learned again on each shuffle;
(4) diversity: in each complex, the descriptor with the strongest correlation in its general direction;
(5) the order: buried surface with the descriptors weighted by importance, each complex left out (as importance_weighted_test.py),
    reported subcomplexes recovered of 66 for the three methods.

  python3 joint_descriptors_test.py   ->  joint_descriptors_test.json, joint_descriptors_test.txt"""
import os, sys, json, math
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT
ld = lambda f: json.load(open(os.path.join(HERE, f))); PF = ld("distance_profile_features.json"); BR = ld("bond_range_features.json"); PR = ld("polar_range_features.json"); ED = PR["edges"]; ix = lambda v: ED.index(v) + 1
P = list(W.cases); ind = set(ld("independent_networks.json"))
for p in P:
    f1 = {frozenset((x["a"], x["b"])): x for x in PF[p]}; f2 = {frozenset((x["a"], x["b"])): x for x in BR[p]}; f3 = {frozenset((x["a"], x["b"])): x for x in PR["complexes"][p]}
    for x in W.cases[p]["I"]:
        k = frozenset((x["a"], x["b"])); s = x["s"]; q = f3[k]; tot = lambda c: sum(q[c][ix(5):ix(10)])
        x["atom pairs within 8 A"] = f1[k]["pairs"]["8"] / s; x["carbon pairs within 4.5 A"] = f2[k]["carbon_carbon"] / s; x["N/O pairs within 3.5 A"] = f2[k]["hydrogen_bond_range"] / s
        x["N/O pairs at 5-7 A"] = sum(q["polar"][ix(5):ix(7)]) / s; x["charged groups within 12 A"] = (sum(q["opposite"]) + sum(q["like"])) / s; x["polar share at 5-10 A"] = tot("polar") / max(1, tot("polar") + tot("carbon") + tot("mixed"))
DESC = W.DESC + ("roughness", "atom pairs within 8 A", "carbon pairs within 4.5 A", "N/O pairs within 3.5 A", "N/O pairs at 5-7 A", "charged groups within 12 A", "polar share at 5-10 A")
allr = [x for p in P for x in W.cases[p]["I"]]; lx = np.array([math.log(x["s"]) for x in allr]); RES = {}
for k in DESC:
    y = np.array([x[k] for x in allr], float); b1, b0 = np.polyfit(lx, y, 1); RES[k] = (b0, b1)
def cr(v):                                   # centred, normalised ranks; zeros if constant
    r = rankdata(v) - (len(v) + 1) / 2.0; n = np.linalg.norm(r); return r / n if n > 1e-12 else r * 0
C = []                                       # per complex: rank matrix of the descriptors, z matrix, steps
for p in P:
    I = W.cases[p]["I"]; st = np.array([x["step"] for x in I], float)
    if np.ptp(st) == 0: continue
    V = np.array([[x[k] - (RES[k][0] + RES[k][1] * math.log(x["s"])) for x in I] for k in DESC]); sd = V.std(1, keepdims=True); Z = np.where(sd > 1e-12, (V - V.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1), 0)
    C.append(dict(p=p, R=np.array([cr(v) for v in V]), Z=Z, st=st, ok=np.array([np.ptp(v) > 1e-12 for v in V])))
OK = np.array([c["ok"] for c in C], float)
def stats(steps):
    r = np.array([c["R"] @ cr(s) for c, s in zip(C, steps)]); mean = (r * OK).sum(0) / OK.sum(0); tot = (r * OK).sum(0); comp = []
    for i, (c, s) in enumerate(zip(C, steps)):
        sg = -np.sign(tot - r[i] * OK[i]); comp.append(float(cr(sg @ c["Z"]) @ cr(s)))
    return r, mean, float((mean ** 2).sum()), comp
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}; rng = np.random.default_rng(1); N = 5000
    r0, m0, q0, c0 = stats([c["st"] for c in C]); nm = np.zeros((N, len(DESC))); nq = np.zeros(N); nc = np.zeros(N)
    for t in range(N):
        _, m, q, c = stats([rng.permutation(c["st"]) for c in C]); nm[t] = m; nq[t] = q; nc[t] = np.mean(c)
    out(f"{len(C)} complexes, {sum(len(c['st']) for c in C)} interfaces, {N} shuffles of the closing steps within each complex")
    out(f"\n(1) each descriptor beyond size: mean correlation with the closing step (negative = goes with closing early)\n{'descriptor':30s} {'mean':>6s} {'neg/pos':>8s} {'p':>7s}"); res["alone"] = {}
    for j, k in enumerate(DESC):
        pv = float(((np.abs(nm[:, j]) >= abs(m0[j]) - 1e-12).sum() + 1) / (N + 1)); neg = int(((r0[:, j] < -1e-12) & (OK[:, j] > 0)).sum()); pos = int(((r0[:, j] > 1e-12) & (OK[:, j] > 0)).sum())
        res["alone"][k] = dict(mean=float(m0[j]), negative=neg, positive=pos, p=pv); out(f"{k:30s} {m0[j]:6.2f} {neg:4d}/{pos:<3d} {pv:7.4f}")
    ps = sorted(v["p"] for v in res["alone"].values()); holm = min(1.0, max(min(1.0, (len(ps) - i) * p) for i, p in enumerate(ps[:1]))); out(f"smallest p times twelve: {min(1.0, 12 * ps[0]):.3f};  descriptors with p < 0.05: {sum(p < 0.05 for p in ps)} of 12")
    pq = float(((nq >= q0 - 1e-12).sum() + 1) / (N + 1)); res["whole set"] = dict(statistic=q0, null_mean=float(nq.mean()), p=pq); out(f"\n(2) the whole set: sum of squared means {q0:.3f}; under shuffling mean {nq.mean():.3f}, 95th percentile {np.quantile(nq, 0.95):.3f};  p = {pq:.4f}")
    pc = float(((nc <= np.mean(c0) + 1e-12).sum() + 1) / (N + 1)); res["composite"] = dict(mean=float(np.mean(c0)), negative=int(sum(v < -1e-12 for v in c0)), positive=int(sum(v > 1e-12 for v in c0)), null_mean=float(nc.mean()), p=pc, per_complex={c["p"]: v for c, v in zip(C, c0)})
    out(f"(3) the composite, directions from the other complexes: mean correlation {np.mean(c0):.2f}, negative in {res['composite']['negative']} complexes and positive in {res['composite']['positive']};  under shuffling mean {nc.mean():.2f};  p = {pc:.4f}")
    a = [v for c, v in zip(C, c0) if c["p"] not in ind]; b = [v for c, v in zip(C, c0) if c["p"] in ind]; out(f"    21 complexes: mean {np.mean(a):.2f}, negative {sum(v < 0 for v in a)} of {len(a)};  4 complexes: mean {np.mean(b):.2f}, negative {sum(v < 0 for v in b)} of {len(b)}")
    sg = np.sign(m0); best = {}; 
    for i, c in enumerate(C):
        v = np.where(OK[i] > 0, r0[i] * sg, -9); j = int(np.argmax(v)); best[DESC[j]] = best.get(DESC[j], 0) + 1
    res["diversity"] = best; out("\n(4) the descriptor with the strongest correlation in its general direction, by complex: " + ", ".join(f"{k} {v}" for k, v in sorted(best.items(), key=lambda t: -t[1])))
    agree = [(r0[i] * sg > 1e-12)[OK[i] > 0].mean() for i in range(len(C))]; out(f"    share of the descriptors that lean in their general direction within a complex: median {np.median(agree):.2f}, range {min(agree):.2f}-{max(agree):.2f}")
    def loo(desc, grp=P):
        keep = W.DESC; W.DESC = desc; t = {m: 0.0 for m in W.METHODS}; g = {m: [0.0, 0.0] for m in W.METHODS}
        for p in P:
            c = W.cases[p]; line, imp = W.learn([q for q in P if q != p]); E = W.scored(c["I"], line, imp) if desc is not None else None
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); v = sum(c["score"](tr) for tr in ts) / len(ts); t[m] += v; g[m][p in ind] += v
        W.DESC = keep; return t, g
    out(f"\n(5) reported subcomplexes recovered of 66 (21 complexes + 4 complexes), each complex left out\n{'':46s}" + "".join(f"{m:>26s}" for m in W.METHODS)); res["order"] = {}
    t = {m: 0.0 for m in W.METHODS}; g = {m: [0.0, 0.0] for m in W.METHODS}
    for p in P:
        c = W.cases[p]; E = [(x["a"], x["b"], x["s"]) for x in c["I"]]
        for m in W.METHODS: ts = CT.trees(m, c["ch"], E); v = sum(c["score"](tr) for tr in ts) / len(ts); t[m] += v; g[m][p in ind] += v
    rows = [("buried surface alone", t, g)] + [(lab, *loo(d)) for lab, d in (("with the five earlier descriptors", W.DESC), ("with the six distance descriptors", DESC[6:]), ("with all twelve descriptors", DESC))]
    for lab, t, g in rows: res["order"][lab] = dict(total=t, by_set=g); out(f"{lab:46s}" + "".join(f"{t[m]:>10.1f} ({g[m][0]:.1f} + {g[m][1]:.1f})  " for m in W.METHODS))
    json.dump(res, open(os.path.join(HERE, "joint_descriptors_test.json"), "w"), indent=1); open(os.path.join(HERE, "joint_descriptors_test.txt"), "w").write("\n".join(L) + "\n")
