"""Baselines without a neural network, on 7ARC. They show what part of the exact policy comes from counting and what from the weights."""
import sys, os, math, json
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "../neural"); here = os.getcwd(); os.chdir("../neural")
import numpy as np, torch
from common_v2 import *
from metrics import full_metrics
P = arc_problem(); Pz = Problem(P.adj, np.zeros_like(P.W))            # Pz: same network, all weights equal (pure counting)
size = P.bits.sum(1); ldf = torch.tensor([0.0, 0.0] + [math.log(math.prod(range(1, 2 * k - 2, 2))) for k in range(2, 17)])   # log (2k-3)!!
by = {}
for m, z in P.logZ.items(): by.setdefault(bin(m).count("1"), []).append(z)
mean_by_size = torch.tensor([0.0] + [float(np.mean(by[k])) for k in range(1, 17)])
cnt = torch.zeros(1 << 16, dtype=torch.float64); ex = torch.zeros(1 << 16, dtype=torch.float64)
for m, z in Pz.logZ.items(): cnt[m] = z
for m, z in P.logZ.items(): ex[m] = z
pot = lambda P_, m: torch.from_numpy(P_.states[m][2]).double()
B = {
 "uniform choice": lambda P_, m, a, b: torch.zeros(len(a), dtype=torch.float64),
 "weight of the join only": lambda P_, m, a, b: pot(P_, m),
 "weight x (2k-3)!! count of each part (formula, no fitting)": lambda P_, m, a, b: pot(P_, m) + ldf[size[a].long()] + ldf[size[b].long()],
 "weight x mean exact log Z for that size (best function of size alone; uses exact answers)": lambda P_, m, a, b: pot(P_, m) + mean_by_size[size[a].long()] + mean_by_size[size[b].long()],
 "exact tree counts of the parts, weights ignored": lambda P_, m, a, b: cnt[a] + cnt[b],
 "weight x exact tree counts of the parts (weights not propagated)": lambda P_, m, a, b: pot(P_, m) + cnt[a] + cnt[b],
 "exact": lambda P_, m, a, b: pot(P_, m) + ex[a] + ex[b]}
out = {}
for name, f in B.items():
    r = full_metrics(f, P); r.pop("pairs"); out[name] = r
    print(f"{name[:66]:66s} TV {r['mean_tv']:.3f}  visit-weighted {r['visit_weighted_tv']:.3f}  full {r['tv_full']:.3f}  KL {r['tree_kl']:7.3f}  ESS {100 * r['ess_exact']:6.2f}%  single {r['single_chain_mass']:.2f}  pair max err {r['pair_max_err']:.3f} corr {r['pair_corr']:.3f}", flush=True)
json.dump(out, open(os.path.join(here, "baselines.json"), "w"), indent=1)
