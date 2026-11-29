"""Put the original runs (seeds 19-21) and the reruns (seeds 22-24, ablations, controls) side by side.
Reads the stored results and the independent re-evaluations (old_models.json, new_models.json); writes combined.json."""
import json, glob, os, re, collections
old = json.load(open("old_models.json")); new = json.load(open("new_models.json"))
def rng(v, nd=3, scale=1.0):
    v = [scale * x for x in v if x is not None]
    if not v: return "--"
    a, b = f"{min(v):.{nd}f}", f"{max(v):.{nd}f}"
    return a if a == b else f"{a}--{b}"
groups = collections.OrderedDict()
for label, d, res in (("A", old, "../neural/results"), ("B", new, "../neural/results_rerun")):
    for tag, r in sorted(d.items()):
        seed = int(tag.rsplit("_", 1)[1]); name = tag.rsplit("_", 1)[0]
        o = json.load(open(f"{res}/{tag}.json"))
        r = dict(r); r["train_s"] = o.get("train_seconds"); r["logZ_error"] = o.get("logZ_error"); r["seed"] = seed
        if "importance" in o: r["is_err"] = abs(o["importance"]["logZ_estimate"] - o["exact_logZ"]); r["ess_sampled"] = o["importance"]["ESS"] / o["importance"]["samples"]
        if "benchmark_tv" in o and o["benchmark_tv"]: r["bench"] = o["benchmark_tv"]
        r["trees"] = o.get("trajectories") or (o["steps"] * o["batch"] if "objective" in o else None)
        set_ = "A" if label == "A" else ("R" if seed == 19 else "B")      # R: same-seed repeat of an original run
        groups.setdefault(name, {}).setdefault(set_, []).append(r)
out = {}
for name, sets in groups.items():
    out[name] = {}
    for s, L in sets.items():
        d = dict(seeds=sorted(x["seed"] for x in L), all_match=all(x["matches_stored"] for x in L),
                 mean_tv=rng([x["mean_tv"] for x in L]), visit_tv=rng([x["visit_weighted_tv"] for x in L]), tv_full=rng([x["tv_full"] for x in L]),
                 kl=rng([x["tree_kl"] for x in L], 2), ess_exact=rng([x["ess_exact"] for x in L], 1, 100), single=rng([x["single_chain_mass"] for x in L], 2),
                 pair_max=rng([x["pair_max_err"] for x in L]), pair_corr=rng([x["pair_corr"] for x in L], 2), top20=rng([x["top20_overlap"] for x in L], 0),
                 logZ_err=rng([x.get("logZ_error") for x in L], 2), ess_sampled=rng([x.get("ess_sampled") for x in L], 0, 100), is_err=rng([x.get("is_err") for x in L], 3),
                 train_min=rng([x["train_s"] for x in L], 0, 1 / 60), trees=L[0]["trees"])
        if "bench" in L[0]: d["bench"] = {n: rng([x["bench"][n] for x in L]) for n in ("6", "8", "9")}
        if "beta3" in L[0]: d["beta3"] = {k: rng([x["beta3"][k] for x in L], 3 if k != "ess_exact" else 1, 100 if k == "ess_exact" else 1) for k in L[0]["beta3"]}
        out[name][s] = d
        print(f"{name:34s} {s} seeds {d['seeds']} match {d['all_match']} | TV {d['mean_tv']} full {d['tv_full']} KL {d['kl']} | ESS exact {d['ess_exact']}% sampled {d['ess_sampled']}% | logZ err {d['logZ_err']} IS {d['is_err']} | pairs max {d['pair_max']} corr {d['pair_corr']} top20 {d['top20']} | {d['train_min']} min" + (f" | beta3 {d['beta3']}" if 'beta3' in d else "") + (f" | bench {d['bench']}" if 'bench' in d else ""))
json.dump(out, open("combined.json", "w"), indent=1)
