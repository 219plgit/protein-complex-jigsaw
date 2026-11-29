"""What PCJ-GFN has learned: log F of every subcomplex of 7ARC against the exact log Z, and against the log number of trees."""
import sys, os, json, glob; here = os.getcwd(); os.chdir("../neural"); sys.path.insert(0, os.getcwd())
import numpy as np, torch
import common_v2; from common_v2 import *
src = open("train_recursive.py").read(); ns = dict(vars(common_v2)); ns.update(nn=torch.nn, torch=torch); exec(src[src.index("def arc(beta)"):src.index("model = Recursive()")], ns); Recursive = ns["Recursive"]
P = arc_problem(); P0 = Problem(P.adj, 0.0 * P.W)             # P0: equal weights, so its log Z is the log number of trees
ms = np.array(sorted(m for m in P.logZ if bin(m).count("1") >= 2)); k = np.array([bin(m).count("1") for m in ms])
z = np.array([P.logZ[m] for m in ms]); c = np.array([P0.logZ[m] for m in ms]); wpart = z - c
adj = np.array(P.adj); loops = np.array([sum(adj[i][j] > 0 for i in range(P.n) for j in range(i) if m >> i & 1 and m >> j & 1) for m in ms]) - k + 1
out = dict(n=len(ms), exact=dict(corr_logZ_logcount=float(np.corrcoef(z, c)[0, 1]), sd_weight_part=float(wpart.std()), sd_logZ=float(z.std()),
           r2_size=float(1 - np.var(z - np.array([z[k == s].mean() for s in k])) / np.var(z))))
runs = [("../neural/results", f"recursive_flow_{s}") for s in (19, 20, 21)] + [("results_rerun", f"recursive_flow_{s}") for s in (22, 23, 24)] \
     + [("../neural/results", f"recursive_distill_{s}") for s in (19, 20, 21)] + [("results_rerun", f"recursive_distill_{s}") for s in (22, 23, 24)] \
     + [("results", "recursive_flow_scalars_22"), ("results", "recursive_flow_size_22")]
keep = {}
for d, tag in runs:
    o = json.load(open(f"{d}/{tag}.json")); mdl = Recursive(); mdl.load_state_dict(torch.load(f"{d}/{tag}.pt")); Recursive.ablate = o.get("ablate", "none"); mdl.eval()
    with torch.no_grad(): f = mdl.log_flow(P, torch.tensor(ms)).numpy().astype(float)
    err = f - z; lw = f - c
    r = dict(corr=float(np.corrcoef(f, z)[0, 1]), mae=float(np.abs(err).mean()), mae_per_join=float((np.abs(err) / (k - 1)).mean()), bias=float(err.mean()), max_abs=float(np.abs(err).max()),
             corr_weight_part=float(np.corrcoef(lw, wpart)[0, 1]), err_weight_part_explained=float(1 - np.var(lw - wpart) / np.var(wpart)),
             mae_by_size={int(s): float(np.abs(err[k == s]).mean()) for s in (2, 4, 8, 12, 16)}, mae_by_loops={int(l): float(np.abs(err[loops == l]).mean()) for l in (0, 1, 2, 5, 10, 20) if (loops == l).any()},
             corr_within_size=float(np.mean([np.corrcoef(f[k == s], z[k == s])[0, 1] for s in range(4, 15)])))
    out[tag] = r; keep[tag] = f
    print(tag, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
print(out["exact"]); os.chdir(here); json.dump(out, open("learned_values.json", "w"), indent=1)
np.savez("learned_values.npz", ms=ms, k=k, loops=loops, z=z, c=c, **keep)
