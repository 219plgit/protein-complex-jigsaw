"""Reload the saved weights of every reported model, recompute its numbers on 7ARC independently of the training script,
compare with the stored result, and add measures the training scripts did not compute. usage: reevaluate.py <results dir> <out.json>"""
import sys, os, json, glob, math, time; here = os.getcwd(); sys.path.insert(0, here); res_dir = os.path.abspath(sys.argv[1]); outp = os.path.abspath(sys.argv[2]); os.chdir("../neural"); sys.path.insert(0, os.getcwd())
import numpy as np, torch
import common_v2; from common_v2 import *
from metrics import full_metrics
src = open("train_recursive.py").read(); ns = dict(vars(common_v2)); ns.update(nn=torch.nn, torch=torch); exec(src[src.index("def arc(beta)"):src.index("model = Recursive()")], ns); Recursive, Table = ns["Recursive"], ns["Table"]
P = arc_problem(); P3 = Problem(P.adj, 3.0 * P.W); P3.reach = P3.exact_reach(); out = json.load(open(outp)) if os.path.exists(outp) else {}
for f in sorted(glob.glob(res_dir + "/*.json")):
    tag = os.path.basename(f)[:-5]
    if tag in out or tag.startswith("summary") or not os.path.exists(f[:-5] + ".pt"): continue
    o = json.load(open(f)); sd = torch.load(f[:-5] + ".pt"); t = time.time(); beta = o.get("beta", 1.0); Pt = P if beta == 1.0 else P3
    if tag.startswith("recursive"):
        m = Recursive(); m.load_state_dict(sd); Recursive.ablate = o.get("ablate", "none"); model = Table(m, Pt)
    else:
        flat = "flat" in tag; m = (Flat if flat else Hierarchical)(flow_head=any(k.startswith("flow.") for k in sd)); m.load_state_dict(sd); model = m
    m.eval(); r = full_metrics(model, Pt); r.pop("pairs"); stored = o["arc"]
    r["matches_stored"] = bool(abs(r["mean_tv"] - stored["mean_tv"]) < 2e-4 and abs(r["tree_kl"] - stored["kl_trees_nats"]) < 2e-3)
    if "importance" in o: r["ess_sampled"] = o["importance"]["ESS"] / o["importance"]["samples"]; r["logZ_error"] = o.get("logZ_error")
    if tag.startswith("recursive_distill"):                 # transfer of the distilled network to the same complex with three times stronger weights
        r3 = full_metrics(Table(m, P3), P3); r["beta3"] = {k: r3[k] for k in ("mean_tv", "tree_kl", "ess_exact", "visit_weighted_tv")}
    out[tag] = r; json.dump(out, open(outp, "w"), indent=1)
    print(f"{tag:34s} {'ok ' if r['matches_stored'] else 'MISMATCH'} TV {r['mean_tv']:.3f} visit-w {r['visit_weighted_tv']:.3f} KL {r['tree_kl']:.3f} ESS exact {100*r['ess_exact']:5.1f}%" + (f" (sampled {100*r['ess_sampled']:.1f}%)" if 'ess_sampled' in r else "") +
          f" | intermediates: max err {r['intermediate_max_err']:.3f}, pairs max {r['pair_max_err']:.3f} corr {r['pair_corr']:.3f}, top-20 overlap {r['top20_overlap']} | {time.time()-t:.0f}s", flush=True)
