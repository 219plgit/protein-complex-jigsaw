"""Check the NumPy port by re-running the released synthetic benchmark and comparing with research/results/summary.csv."""
import sys, csv, random, numpy as np
from hgt_numpy import *
R = sys.argv[1]
modular_graph, ExactMerger = load_released(R + "/hgtflow/prototype.py")
models = [(t or "_seed19", Policy(load_checkpoint(R + "/hgtflow/prototype_results" + t + ".pt"))) for t in ["", "_seed20", "_seed21"]]
rng = random.Random(20261114); rows = []
for n in (6, 8, 9):
    for gi in range(8):
        adj, w, _ = modular_graph(n, rng, modular=(gi % 2 == 0)); T = ExactMerger(adj, w)
        for mask, splits, p in T.states_and_teacher():
            if len(splits) < 2: continue
            a64, w64 = adj.astype(float), w.astype(float)
            rows.append((n, gi, "uniform", 0.5 * np.abs(np.ones(len(p)) / len(p) - p).sum()))
            for name, m in models:
                rows.append((n, gi, "HGT" + name, 0.5 * np.abs(m.probs(a64, w64, mask, splits) - p).sum()))
ref = {(int(r["n"]), r["model"]): float(r["tv"]) for r in csv.DictReader(open(R + "/results/summary.csv"))}
worst = 0
for n in (6, 8, 9):
    for model in ["HGT_seed19", "HGT_seed20", "HGT_seed21", "uniform"]:
        g = [np.mean([t for (nn, gi, mm, t) in rows if nn == n and mm == model and gi == k]) for k in range(8)]
        mine = float(np.mean(g)); worst = max(worst, abs(mine - ref[(n, model)]))
        print(n, model, round(mine, 6), "released", round(ref[(n, model)], 6))
print("largest difference from the released table:", worst)
