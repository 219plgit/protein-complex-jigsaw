"""Calibrate on one set, test on the other.  Rule written before the calculation.
Weight of an intermediate: exp(lambda * sum of the scores of its internal interfaces), score = atom pairs / mean of the complex.
1. lambda is chosen on the nine pilot complexes only, from the grid 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2: the value with the highest
   mean, over the pilot complexes, of the mean percentile of the reported intermediates; ties go to the smaller value.
2. That one value is applied once to the ten held-out complexes and compared with uniform weights (lambda = 0): per complex,
   mean percentile of the reported intermediates; sign test over complexes.
The held-out complexes had been looked at before with lambda = 0.5, 1 and 2 (cohesion_test.py); this is disclosed."""
import sys, os, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout_test as H, cohesion_test as C
GRID = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)

def mean_pct(cases, lam):
    out = {}
    for name, (chains, E, reported) in cases.items():
        S, ix = C.supports(chains, E, lam); per = []
        for label, sets in reported:
            masks = [sum(1 << ix[c] for c in s) for s in sets]; masks = [m for m in masks if m in S]
            if masks: per.append(C.percentiles(S, masks)[0])
        out[name] = sum(per) / len(per)
    return out

if __name__ == "__main__":
    net = json.load(open(sys.argv[1])); pilot = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "composition", "ss_score.json"))); held = {}
    for pdb, (f, which, use, kind, reported) in H.SETS.items():
        d = net[f]; chains = [c for c in d["chains"] if use is None or c in use]; E = [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in chains and e["b"] in chains]; rep = []
        for label, spec in reported:
            if spec == "minus R2": sets = [[c for c in chains if c not in pair] for pair in (["B", "D"], ["B-2", "D-2"], ["B-3", "D-3"])]
            elif isinstance(spec, dict): sets = [sum((list(p) for p in combo), []) for combo in itertools.product(*[itertools.combinations([c for c in chains if kind[c] == k], q) for k, q in spec.items()])]
            else: sets = [list(x) for x in spec]
            rep.append((label, sets))
        held[pdb] = (chains, E, rep)
    QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
    pc = {p: (pilot[p]["chains"], [(pilot[p]["chains"][e["i"]], pilot[p]["chains"][e["j"]], e["atom_pairs"]) for e in pilot[p]["interfaces"]], [(q, [list(q)]) for q in qs]) for p, qs in QUERY.items()}
    # step 1: the pilot only
    cal = {lam: mean_pct(pc, lam) for lam in (0.0,) + GRID}; score = {lam: sum(v.values()) / len(v) for lam, v in cal.items()}
    best = max(GRID, key=lambda l: (round(score[l], 9), -l))
    print("pilot, mean percentile by lambda:", {l: round(s, 4) for l, s in score.items()}, "-> chosen", best, flush=True)
    # step 2: the held-out complexes, once
    u = mean_pct(held, 0.0); w = mean_pct(held, best)
    better = [k for k in held if w[k] > u[k] + 1e-9]; worse = [k for k in held if w[k] < u[k] - 1e-9]
    res = dict(grid=list(GRID), pilot_mean_percentile={str(l): s for l, s in score.items()}, chosen_lambda=best,
               heldout={k: dict(set=H.SETS[k][1], uniform=u[k], weighted=w[k]) for k in held},
               summary=dict(complexes=len(held), weighted_better=len(better), uniform_better=len(worse), ties=len(held) - len(better) - len(worse), sign_test_two_sided_p=C.sign(len(better), len(worse)),
                            mean_percentile_weighted=sum(w.values()) / len(w), mean_percentile_uniform=sum(u.values()) / len(u),
                            set_A=dict(weighted_better=sum(H.SETS[k][1] == "A" for k in better), uniform_better=sum(H.SETS[k][1] == "A" for k in worse)),
                            set_B=dict(weighted_better=sum(H.SETS[k][1] == "B" for k in better), uniform_better=sum(H.SETS[k][1] == "B" for k in worse))))
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "calibrated_test.json"), "w"), indent=1)
    for k, v in res["heldout"].items(): print(k, v["set"], f"uniform {v['uniform']:.3f}  weighted {v['weighted']:.3f}  {'+' if k in better else '-' if k in worse else '='}")
    print(res["summary"])
