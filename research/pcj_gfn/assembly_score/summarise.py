import json, os, sys
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
res = [r for p in (0, 1) for r in json.load(open(os.path.join(HERE, f"decoys_7arc_{p}.json")))]
nat = next(r for r in res if r["kind"] == "native"); out = dict(native=nat, n=len(res))
print("runs", len(res), "| native: score", round(nat["score"], 4), "rank score", round(nat["rank_score"], 3), "allowed", nat["allowed"])
for kind in ("replaced", "removed", "added"):
    R = [r for r in res if r["kind"] == kind]; out[kind] = {}
    for k in sorted({r["k"] for r in R}):
        S = [r for r in R if r["k"] == k]; sc = [r["score"] for r in S]; rs = [r["rank_score"] for r in S]; al = [r["allowed"] for r in S]
        out[kind][k] = dict(n=len(S), score_median=float(np.median(sc)), score_min=min(sc), score_max=max(sc), rank_score_median=float(np.median(rs)), allowed_mean=float(np.mean(al)),
                            all_allowed=sum(a == 10 for a in al), beats_native=sum(x >= nat["score"] for x in sc), beats_native_rank=sum(x >= nat["rank_score"] for x in rs))
        print(f"{kind:9s} k={k:2d} n={len(S):2d} native share {1 - k / 46 if kind != 'added' else 46 / (46 + k):.2f} | score median {np.median(sc):.4f} [{min(sc):.4f}, {max(sc):.4f}] | rank score median {np.median(rs):.3f} | allowed {np.mean(al):.1f}/10, all ten in {sum(a == 10 for a in al)} | score >= native in {sum(x >= nat['score'] for x in sc)}, rank score >= native in {sum(x >= nat['rank_score'] for x in rs)}")
    x = [r["native_kept"] / max(r["n_interfaces"], 46) for r in R]
    for key in ("score", "rank_score", "allowed"):
        rho, p = spearmanr(x, [r[key] for r in R]); out[kind]["spearman_" + key] = [float(rho), float(p)]; print(f"   Spearman of {key} with the share of native interfaces: {rho:.2f} (p = {p:.1e}, n = {len(R)})")
json.dump(out, open(os.path.join(HERE, "decoys_7arc_summary.json"), "w"), indent=1)
