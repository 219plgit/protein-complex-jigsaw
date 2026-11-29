import sys, os, math; sys.path.insert(0, os.getcwd()); sys.path.insert(0, "../neural"); os.chdir("../neural")
import numpy as np, torch
from common_v2 import *
from metrics import full_metrics
P1 = arc_problem(); Pz = Problem(P1.adj, np.zeros_like(P1.W)); cnt = torch.zeros(1 << 16, dtype=torch.float64)
for m, z in Pz.logZ.items(): cnt[m] = z
for beta in (1.0, 3.0, 6.0):
    P = Problem(P1.adj, beta * P1.W); P.reach = P.exact_reach()
    r = full_metrics(lambda P_, m, a, b: cnt[a] + cnt[b], P); u = full_metrics(lambda P_, m, a, b: torch.zeros(len(a), dtype=torch.float64), P)
    print(f"beta {beta}: log Z {P.logZ[P.full]:.2f} (log count {Pz.logZ[Pz.full]:.2f}) | count-only policy: TV {r['mean_tv']:.3f} KL {r['tree_kl']:.2f} ESS {100*r['ess_exact']:.1f}% | uniform: TV {u['mean_tv']:.3f} KL {u['tree_kl']:.2f} | exact single-chain mass {r['single_chain_mass']:.2f}", flush=True)
