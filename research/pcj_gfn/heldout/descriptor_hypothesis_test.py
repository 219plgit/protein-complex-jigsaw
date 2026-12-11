"""A descriptor as a hypothesis: does weighting by it move probability towards the intermediates seen in experiment?

Two regimes of the exact calculation on each of the 25 complexes with reported subcomplexes (join weight "time"):
  regime 1   no weights: every assembly tree counts the same;
  regime 2   weights from a descriptor of the interfaces, or from an ensemble of descriptors.
A descriptor states a hypothesis, "interfaces with more of it close first".  Its test: the mean log support of the reported
subcomplexes under the descriptor minus that under no weights, complex by complex (complexes where it is higher and lower; Wilcoxon
signed-rank test; a negative mean with a small p supports the opposite hypothesis, "close last").  Two forms:
  alone         score = exp(z), z the descriptor standardised within the complex, against no weights;
  beside size   score = exp(z_size + z'), z' the descriptor beyond size, against exp(z_size).
The ensembles are compared with no weights and with buried surface itself as the score.
Descriptors: size; the five of importance_weighted_test.py; atom pairs within 12 A; the polar share of the atom pairs at 5-10 A;
the effective number of residues that carry the contacts; interlocked pairs (1 - pair_free); disorder in both chains and interface
residues predicted unfolded (disorder_test.py).  Ensembles: the fixed importances, and the weights learned with each complex left
out (learned_join_weight.json).  Supports are exact (the recursion of learned_join_weight.py).

  python3 descriptor_hypothesis_test.py   ->  descriptor_hypothesis_test.json, descriptor_hypothesis_test.txt"""
import os, sys, json, math, warnings, statistics as st
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); warnings.filterwarnings("ignore")
import importance_weighted_test as W, learned_join_weight as LJ
from scipy.stats import wilcoxon
ld = lambda f: json.load(open(os.path.join(HERE, f))); P = list(W.cases); key = lambda x: frozenset((x["a"], x["b"]))
DI, PR, PA, CF, DS = ld("distance_features.json"), ld("polar_range_features.json"), ld("patch_features.json"), ld("cofold_features.json"), ld("disorder_features.json"); ED = PR["edges"]; ix = lambda v: ED.index(v) + 1
for p in P:
    f = {n: {key(x): x for x in (d[p] if n != "PR" else d["complexes"][p]) } for n, d in (("DI", DI), ("PR", PR), ("PA", PA), ("CF", CF))}; g = {key(x): x for x in DS[p]["interfaces"]}; c = DS[p]["chains"]
    for x in W.cases[p]["I"]:
        k = key(x); q = f["PR"][k]; tot = lambda cl: sum(q[cl][ix(5):ix(10)])
        x["h"] = {"atom pairs within 12 A": math.log(f["DI"][k]["pairs_12"]), "polar share at 5-10 A": tot("polar") / max(1, tot("polar") + tot("carbon") + tot("mixed")), "effective number of residues": f["PA"][k].get("effective_residues", 1.0),
                  "interlocked pair": 1.0 - f["CF"][k]["pair_free"], "disorder in both chains": min(c[x["a"]]["unfolded"], c[x["b"]]["unfolded"]), "interface residues predicted unfolded": max(g[k]["unfolded_a"], g[k]["unfolded_b"])}
        for d in W.DESC: x["h"][d] = x[d]
NAMES = list(W.DESC) + ["atom pairs within 12 A", "polar share at 5-10 A", "effective number of residues", "interlocked pair", "disorder in both chains", "interface residues predicted unfolded"]
allr = [x for p in P for x in W.cases[p]["I"]]; lx = [math.log(x["s"]) for x in allr]; mx = sum(lx) / len(lx); LINE = {}
for d in NAMES:
    y = [x["h"][d] for x in allr]; my = sum(y) / len(y); b1 = sum((u - mx) * (v - my) for u, v in zip(lx, y)) / sum((u - mx) ** 2 for u in lx); LINE[d] = (my, b1)
def z(v):
    v = torch.tensor(v); sd = v.std(unbiased=False); return (v - v.mean()) / sd if sd > 1e-12 else v * 0
def logsup(C, logscore):
    with torch.enable_grad(): s, _ = C.supports(C.u(logscore))
    return float(torch.log(s.detach().clamp(min=1e-300)).mean())
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}; line, imp = W.learn(P); CX = {p: LJ.Complex(p).features(line) for p in P}
    base = {}; size = {}; surf = {}; alone = {d: {} for d in NAMES}; beside = {d: {} for d in NAMES}; fixed = {}
    for p in P:
        C = CX[p]; I = W.cases[p]["I"]; zs = z([math.log(x["s"]) for x in I]); base[p] = logsup(C, zs * 0); size[p] = logsup(C, zs); surf[p] = logsup(C, torch.log(torch.tensor([x["s"] for x in I]))); fixed[p] = logsup(C, sum(imp[k] * C.Z[:, i] for i, k in enumerate(LJ.KEYS)))
        for d in NAMES:
            alone[d][p] = logsup(C, z([x["h"][d] for x in I])); beside[d][p] = logsup(C, zs + z([x["h"][d] - (LINE[d][0] + LINE[d][1] * (math.log(x["s"]) - mx)) for x in I]))
    def cmp(a, b):
        d = [a[p] - b[p] for p in P]; nz = [v for v in d if abs(v) > 1e-12]; return dict(mean=sum(d) / len(d), higher=sum(v > 1e-12 for v in d), lower=sum(v < -1e-12 for v in d), p=float(wilcoxon(nz).pvalue) if len(nz) > 5 else float("nan"))
    f = lambda r: f"{r['mean']:+6.2f} {r['higher']:4d}/{r['lower']:<3d} {r['p']:7.3f}"
    out(f"mean log support of the reported subcomplexes: no weights {st.mean(base.values()):.2f}; buried surface {st.mean(surf.values()):.2f}; size standardised {st.mean(size.values()):.2f}; ensemble with fixed importances {st.mean(fixed.values()):.2f}")
    out(f"\n{'hypothesis: more of it closes first':40s} | {'alone, against no weights':^26s} | {'beside size, against size alone':^30s}\n{'':40s} | {'mean':>6s} {'up/down':>8s} {'p':>7s}    | {'mean':>6s} {'up/down':>8s} {'p':>7s}")
    r = cmp(surf, base); res["buried surface"] = dict(alone=r); out(f"{'size (buried surface)':40s} | {f(r)}    |")
    r = cmp(size, base); res["size, standardised"] = dict(alone=r); out(f"{'size, standardised':40s} | {f(r)}    |")
    for d in NAMES:
        a, b = cmp(alone[d], base), cmp(beside[d], size); res[d] = dict(alone=a, beside_size=b); out(f"{d:40s} | {f(a)}    | {f(b)}")
    out('ensembles (second column: against buried surface)'); r1, r2 = cmp(fixed, base), cmp(fixed, surf); res["ensemble, fixed importances"] = dict(alone=r1, against_buried_surface=r2); out(f"{'ensemble, fixed importances':40s} | {f(r1)}    | {f(r2)}")
    lj = ld("learned_join_weight.json")["folds"]; lo = {k[10:]: v for k, v in lj.items() if k.startswith("left out")}
    if len(lo) == len(P):
        le = {p: lo[p]["learned"]["mean_log_support"] for p in P}; r1, r2 = cmp(le, base), cmp(le, surf); res["ensemble, learned with each complex left out"] = dict(alone=r1, against_buried_surface=r2); out(f"{'ensemble, learned, each complex left out':40s} | {f(r1)}    | {f(r2)}")
    json.dump(res, open(os.path.join(HERE, "descriptor_hypothesis_test.json"), "w"), indent=1); open(os.path.join(HERE, "descriptor_hypothesis_test.txt"), "w").write("\n".join(L) + "\n")
