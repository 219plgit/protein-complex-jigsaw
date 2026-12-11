"""Shapley values of the descriptors: what each contributes to an ensemble, averaged over all ensembles it can join.

Players: eight descriptors, each with the direction of its hypothesis fixed beforehand (+ closes first, - closes last):
  size +, apolar fraction +, uncharged fraction +, hot-spot fraction -, hydrogen-bond density -, least compact chain -,
  polar share of the atom pairs at 5-10 A -, interface residues predicted unfolded -.
Value of an ensemble S: the mean log support of the reported subcomplexes when the score of an interface is exp(sum over S of
direction x z), z the descriptor standardised within the complex (all but size taken beyond size), computed exactly with the join
weight "time" on each of the 25 complexes; the empty ensemble is the regime without weights.  All 256 ensembles are computed.
Shapley value of a descriptor: the weighted mean, over the ensembles without it, of the gain from adding it; the eight values add up
to the value of the full ensemble minus that of no weights.
Read-outs: the Shapley values over the 25 complexes with a bootstrap 95% interval (complexes resampled, 5,000 times, fixed seed);
for each complex the descriptor with the largest Shapley value; the best ensemble among all; and, as a check on that choice,
each complex read with the ensemble that is best on the other 24.

With predictions of the pairs of cofold_jobs.csv (cofold_inputs.py, cofold_compare.py), their interface confidence joins as a ninth
player, "predicted confidence, closes first", taken beyond size like the others; every interface takes the confidence of the pair
of its composition.  The analysis is then made on the complexes whose pairs all have a prediction, and written to
shapley_with_confidence.json and .txt.

  python3 shapley_descriptors_test.py   ->  shapley_descriptors_test.json, shapley_descriptors_test.txt
  python3 shapley_descriptors_test.py --table results.csv | --af3 DIR | --boltz DIR   ->  shapley_with_confidence.json, .txt"""
import os, sys, json, math, itertools, random, warnings, statistics as st
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); warnings.filterwarnings("ignore")
import descriptor_hypothesis_test as D
W, LJ, P = D.W, D.LJ, D.P
PLAYERS = [("size", 1), ("apolar fraction", 1), ("uncharged fraction", 1), ("hot-spot fraction", -1), ("hydrogen-bond density", -1), ("least compact chain", -1), ("polar share at 5-10 A", -1), ("interface residues predicted unfolded", -1)]
def confidence(args):
    """Adds x["h"]["predicted confidence"] to the interfaces of the complexes whose pairs all have a prediction; returns those complexes."""
    import argparse, csv, benchmark_test as B, cofold_compare as CC
    from heldout_test import SETS
    from cofold_inputs import job_name
    ap = argparse.ArgumentParser(); ap.add_argument("--table"); ap.add_argument("--af3"); ap.add_argument("--boltz"); a = ap.parse_args(args); R = CC.read(a); jobs = [j for j in csv.DictReader(open(os.path.join(HERE, "cofold_jobs.csv"))) if j["size"] == "2"]; ok = []
    for p in sorted({j["complex"] for j in jobs}):
        kind = SETS[p][3] if p in LJ.IND else B.KIND.get(p, {x: x for x in W.cases[p]["ch"]}); conf = {}
        for j in (j for j in jobs if j["complex"] == p):
            nm = job_name(p, j["subcomplex"]); hit = R.get(nm) or next((v for k, v in R.items() if nm + "_summary" in k or k == "confidence_" + nm + "_model_0.json"), None)
            if hit and hit.get("iptm") is not None: conf[tuple(sorted(j["composition"].split("+")))] = float(hit["iptm"])
        need = {tuple(sorted((str(kind[x["a"]]), str(kind[x["b"]])))) for x in W.cases[p]["I"]}
        if need <= set(conf):
            for x in W.cases[p]["I"]: x["h"]["predicted confidence"] = conf[tuple(sorted((str(kind[x["a"]]), str(kind[x["b"]]))))]
            ok.append(p)
    return ok
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}; TAG = "shapley_descriptors_test"
    if len(sys.argv) > 1:
        P = confidence(sys.argv[1:]); TAG = "shapley_with_confidence"; PLAYERS = PLAYERS + [("predicted confidence", 1)]
        if len(P) < 4: print(f"predictions cover all pairs of {len(P)} complexes; at least four are needed"); sys.exit()
        allr = [x for p in P for x in W.cases[p]["I"]]; y = [x["h"]["predicted confidence"] for x in allr]; lx = [math.log(x["s"]) for x in allr]; my = sum(y) / len(y); mxx = sum(lx) / len(lx)
        D.LINE["predicted confidence"] = (my - 0.0, sum((u - mxx) * (v - my) for u, v in zip(lx, y)) / sum((u - mxx) ** 2 for u in lx)); D.LINE["predicted confidence"] = (my + D.LINE["predicted confidence"][1] * (D.mx - mxx), D.LINE["predicted confidence"][1])
        out(f"with predicted confidence as a ninth player, on the {len(P)} complexes whose pairs all have a prediction: " + " ".join(P))
    n = len(PLAYERS); line, imp = W.learn(list(W.cases)); V = {}
    for p in P:
        C = LJ.Complex(p).features(line); I = W.cases[p]["I"]; Z = []
        for k, d in PLAYERS:
            Z.append(d * (D.z([math.log(x["s"]) for x in I]) if k == "size" else D.z([x["h"][k] - (D.LINE[k][0] + D.LINE[k][1] * (math.log(x["s"]) - D.mx)) for x in I])))
        V[p] = [D.logsup(C, sum((Z[i] for i in range(n) if m >> i & 1), Z[0] * 0)) for m in range(1 << n)]
    fact = math.factorial; wgt = [fact(k) * fact(n - k - 1) / fact(n) for k in range(n)]
    def shap(v): return [sum(wgt[bin(m).count("1")] * (v[m | 1 << i] - v[m]) for m in range(1 << n) if not m >> i & 1) for i in range(n)]
    SH = {p: shap(V[p]) for p in P}; mean = [st.mean(SH[p][i] for p in P) for i in range(n)]; rng = random.Random(1); boot = [[] for _ in range(n)]
    for _ in range(5000):
        s = [rng.choice(P) for _ in P]
        for i in range(n): boot[i].append(sum(SH[p][i] for p in s) / len(s))
    full = st.mean(V[p][-1] for p in P); none = st.mean(V[p][0] for p in P)
    out(f"value without weights {none:.3f}; with all {n} descriptors {full:.3f}; gain {full - none:+.3f} = the sum of the Shapley values ({sum(mean):+.3f})")
    out(f"\n{'descriptor (direction)':46s} {'Shapley value':>14s} {'95% interval':>18s} {'share of the gain':>18s} {'positive in':>12s}"); res["shapley"] = {}
    for i in sorted(range(n), key=lambda i: -mean[i]):
        b = sorted(boot[i]); lo, hi = b[124], b[4874]; pos = sum(SH[p][i] > 1e-12 for p in P); k = f"{PLAYERS[i][0]} ({'+' if PLAYERS[i][1] > 0 else '-'})"
        res["shapley"][PLAYERS[i][0]] = dict(direction=PLAYERS[i][1], value=mean[i], interval=(lo, hi), share=mean[i] / (full - none), positive_complexes=pos); out(f"{k:46s} {mean[i]:+14.3f} {lo:+9.3f} to {hi:+.3f} {100 * mean[i] / (full - none):17.0f}% {pos:9d}/{len(P)}")
    top = {}
    for p in P: top[PLAYERS[max(range(n), key=lambda i: SH[p][i])][0]] = top.get(PLAYERS[max(range(n), key=lambda i: SH[p][i])][0], 0) + 1
    res["largest by complex"] = top; out("\nthe descriptor with the largest Shapley value, by complex: " + ", ".join(f"{k} {v}" for k, v in sorted(top.items(), key=lambda t: -t[1])))
    tot = [st.mean(V[p][m] for p in P) for m in range(1 << n)]; name = lambda m: ", ".join(PLAYERS[i][0] for i in range(n) if m >> i & 1) or "no weights"; order = sorted(range(1 << n), key=lambda m: -tot[m])
    out(f"\nthe five best ensembles of the {1 << n}:"); res["best ensembles"] = []
    for m in order[:5]: res["best ensembles"].append(dict(ensemble=name(m), value=tot[m])); out(f"  {tot[m]:.3f}   {name(m)}")
    out(f"  size alone {tot[1]:.3f};  all {n} {tot[-1]:.3f}")
    lo_v = []; picks = {}
    for p in P:
        m = max(range(1 << n), key=lambda m: sum(V[q][m] for q in P if q != p)); lo_v.append(V[p][m]); picks[name(m)] = picks.get(name(m), 0) + 1
    d = [a - V[p][1] for a, p in zip(lo_v, P)]; up = sum(x > 1e-12 for x in d); dn = sum(x < -1e-12 for x in d)
    from scipy.stats import wilcoxon
    wp = float(wilcoxon([x for x in d if abs(x) > 1e-12]).pvalue); res["best ensemble chosen on the other 24"] = dict(value=st.mean(lo_v), size_alone=tot[1], higher=up, lower=dn, p=wp, picks=picks)
    out(f"\neach complex read with the ensemble that is best on the other 24: {st.mean(lo_v):.3f} (size alone {tot[1]:.3f}); higher than size alone in {up} complexes, lower in {dn} (Wilcoxon p = {wp:.3f})")
    out("  ensembles chosen: " + "; ".join(f"{v} x [{k}]" for k, v in sorted(picks.items(), key=lambda t: -t[1])))
    json.dump(dict(res, per_complex={p: dict(zip([k for k, _ in PLAYERS], SH[p])) for p in P}), open(os.path.join(HERE, TAG + ".json"), "w"), indent=1); open(os.path.join(HERE, TAG + ".txt"), "w").write("\n".join(L) + "\n")
