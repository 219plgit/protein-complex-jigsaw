"""Averaging log F over several trained runs: a geometric mean of the flows, which needs no further training.

The policy of PCJ-GFN and PCJ-WLGFN scores a split by log w(A,B) + log F(A) + log F(B), so averaging log F over runs is the
natural way to combine them; the split probabilities depend on differences of log F, and the runs differ most in the level.
Each run is reloaded from its .pt beside its .json, which says which description it used (--ablate), whether the base of the
recursion was taken exactly (--exact-base) and which weighting it was trained with, so that runs of different kinds can be
combined without being scored wrongly and a run trained under another weighting is skipped rather than mis-evaluated.

  python3 ensemble_eval.py DIR [DIR ...] --weighting equal|time-learned|interfaces [--out FILE.json]

Prints each run and then the ensembles: the runs of each kind together, and all runs together."""
import argparse, glob, json, os, sys, itertools
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "check"))
import common_v2; from common_v2 import *
from metrics import full_metrics
src = open(os.path.join(HERE, "train_recursive.py")).read()
ns = dict(vars(common_v2)); ns.update(nn=torch.nn, torch=torch)
exec(src[src.index("class Recursive"):src.index("Recursive.ablate = a.ablate")], ns)
Recursive, Table = ns["Recursive"], ns["Table"]

def problem(weighting):
    P = arc_problem()
    if weighting == "interfaces": return P
    if weighting == "equal":
        Q = Problem(P.adj, 0.0 * P.W, "interfaces"); Q.reach = Q.exact_reach(); return Q
    return arc_problem(scores=os.path.join(HERE, "learned_7arc.json"), join_weight="time")

def table(pt, meta, P):
    Recursive.ablate = meta.get("ablate", "none")
    Recursive.exact_base = meta.get("exact_base", 0) or 0
    Recursive.exact_logZ = P.logZ if Recursive.exact_base else None
    m = Recursive(); m.load_state_dict(torch.load(pt)); m.eval(); return Table(m, P)

class Ensemble(torch.nn.Module):
    def __init__(self, tabs): super().__init__(); self.t = torch.stack([t.t for t in tabs]).mean(0)
    def forward(self, P, m, a_idx, b_idx): return torch.from_numpy(P.states[m][2]) + self.t[a_idx] + self.t[b_idx]

def line(tag, policy, P, n=None):
    r = full_metrics(policy, P); r.pop("pairs", None); z = float(policy.t[P.full])
    print("%-52s TV %.4f  KL %.3f  ESS %5.1f%%  log Z error %+.3f%s" % (tag, r["mean_tv"], r["tree_kl"], 100 * r["ess_exact"], z - P.logZ[P.full], "" if n is None else "  (%d runs)" % n), flush=True)
    return {k: r[k] for k in ("mean_tv", "tree_kl", "ess_exact")} | {"logZ_error": z - P.logZ[P.full]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--weighting", required=True, choices=("equal", "time-learned", "interfaces")); ap.add_argument("--out", default=None)
    a = ap.parse_args(); P = problem(a.weighting); out = {"weighting": a.weighting, "runs": {}, "ensembles": {}}
    def weighting_of(meta):                           # a run must be read under the weighting it was trained with
        jw = meta.get("join_weight") or "interfaces"; sc = meta.get("scores")
        if float(meta.get("beta", 1.0)) != 1.0: return "weights multiplied by %g" % float(meta["beta"])
        if sc and "all trees equal" in str(sc): return "equal"
        if jw == "time" and sc and str(sc).endswith(".json"): return "time-learned"
        if jw == "interfaces" and (not sc or "atom pairs" in str(sc)): return "interfaces"
        return "other (%s, %s)" % (jw, sc)
    runs = []
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(d, "recursive_flow_*.json"))):
            pt = f[:-5] + ".pt"
            if not os.path.exists(pt): continue
            meta = json.load(open(f)); tag = os.path.basename(f)[:-5]; w = weighting_of(meta)
            if w != a.weighting: print("  skipped %-46s (trained with %s)" % (tag, w)); continue
            runs.append((tag, meta, table(pt, meta, P)))
    if not runs: sys.exit("no runs with saved weights found")
    for tag, meta, T in runs: out["runs"][tag] = line(tag, T, P) | {"seed": meta.get("seed"), "steps": meta.get("steps"), "ablate": meta.get("ablate")}
    kinds = {}
    for tag, meta, T in runs: kinds.setdefault((meta.get("ablate", "none"), meta.get("exact_base", 0) or 0, meta.get("steps"), float(meta.get("beta", 1.0))), []).append(T)
    for (abl, base, steps, beta), tabs in sorted(kinds.items(), key=lambda t: str(t[0])):
        if len(tabs) > 1: out["ensembles"]["%s_base%d_%s" % (abl, base, steps)] = line("ENSEMBLE %s, base %d, %s steps" % (abl, base, steps), Ensemble(tabs), P, len(tabs))
    if len(runs) > 1: out["ensembles"]["all"] = line("ENSEMBLE of every run given", Ensemble([t for _, _, t in runs]), P, len(runs))
    if a.out: json.dump(out, open(a.out, "w"), indent=1); print("written", a.out)
