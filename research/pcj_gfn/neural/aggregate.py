"""Collect the neural results into one table (ranges over seeds)."""
import json, glob, collections
import numpy as np
def rng(v, nd=3):
    v = [x for x in v if x is not None]
    return "--" if not v else (f"{min(v):.{nd}f}" if f"{min(v):.{nd}f}" == f"{max(v):.{nd}f}" else f"{min(v):.{nd}f}--{max(v):.{nd}f}")
rows = collections.OrderedDict()
for f in sorted(glob.glob("results/distill_*.json") + glob.glob("results/flow_*.json") + glob.glob("results/recursive_*.json")):
    o = json.load(open(f)); 
    if f.startswith("results/recursive"): key = ("recursive", o["mode"])
    elif f.startswith("results/distill"): key = ("distilled", o["arch"], o["protocol"])
    else: key = ("flow", o.get("arch", "hier"), o["objective"])
    rows.setdefault(key, []).append(o)
out = {}
for key, L in rows.items():
    a = [o["arc"] for o in L]
    d = dict(seeds=len(L), mean_tv=rng([x["mean_tv"] for x in a]), tv_full=rng([x["tv_full_complex"] for x in a]), kl=rng([x["kl_trees_nats"] for x in a], 2),
             single=rng([x["mass_on_single_chain_splits"] for x in a], 2))
    if key[0] == "recursive":
        d["logZ_err"] = rng([o["logZ_error"] for o in L], 2); d["ESS_frac"] = rng([o["importance"]["ESS"] / o["importance"]["samples"] for o in L], 2); d["train_s"] = rng([o["train_seconds"] for o in L], 0)
        d["is_logZ_err"] = rng([abs(o["importance"]["logZ_estimate"] - o["exact_logZ"]) for o in L], 3); d["eval_s"] = rng([o["eval_seconds"] for o in L], 1)
        if key[1] == "distill": d["bench"] = {n: rng([o["benchmark_tv"][n] for o in L]) for n in ("6", "8", "9")}
        else: d["traj"] = L[0]["trajectories"]
    elif key[0] == "distilled": d["bench"] = {n: rng([o["benchmark_tv"][n] for o in L]) for n in ("6", "8", "9")}; d["train_s"] = rng([o["train_seconds"] for o in L], 0)
    else:
        d["logZ_err"] = rng([o["logZ_error"] for o in L], 2); d["ESS"] = rng([o["importance"]["ESS"] for o in L], 0); d["ESS_frac"] = rng([o["importance"]["ESS"] / o["importance"]["samples"] for o in L], 2)
        d["traj"] = L[0]["steps"] * L[0]["batch"]; d["train_s"] = rng([o["train_seconds"] for o in L], 0)
    out[" / ".join(key)] = d; print(key, d)
json.dump(out, open("results/summary_neural.json", "w"), indent=1)
