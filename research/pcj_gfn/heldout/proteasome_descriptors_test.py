"""The two descriptors that are significant on their own in joint_descriptors_test.py, tested on a complex that had no part in finding
them: the 20S proteasome of ten species (three archaea, one bacterium, six eukaryotes).

Written before the calculation, from the 25 complexes: beyond size, interfaces that close late have (1) a larger polar share of the
atom pairs at 5-10 A and (2) a less compact chain.  Closing steps of the proteasome as in proteasome_depth_test.py (alpha-alpha within
a ring, 1; alpha-beta and beta-beta within a half, 2; beta-beta between the halves, 3; for the bacterium 2 and 3 only).
"Beyond size" uses the straight lines on the logarithm of buried surface fitted on the 25 complexes, unchanged.
For each species: the Spearman correlation of the descriptor beyond size with the closing step (positive = as predicted), and the
median of the descriptor at each step.  Over the species: signs and sign test.  The descriptor as it is (not beyond size) follows.

  python3 proteasome_descriptors_test.py   ->  proteasome_descriptors_test.json, proteasome_descriptors_test.txt"""
import os, sys, json, math, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import proteasome_depth_test as T, joint_descriptors_test as J
from early_strong_test import spearman, sign
F = json.load(open(os.path.join(HERE, "proteasome_descriptors_features.json"))); LINE = {"polar share at 5-10 A": J.RES["polar share at 5-10 A"], "least compact chain": J.RES["least compact chain"]}
for p, d in T.D.items():
    f = {frozenset((x["a"], x["b"])): x for x in F[p]["interfaces"]}; c = F[p]["compactness"]
    for x in d["I"]:
        q = f[frozenset((x["a"], x["b"]))]; x["polar share at 5-10 A"] = q["polar"] / max(1, q["polar"] + q["carbon"] + q["mixed"]); x["least compact chain"] = max(c[x["a"]], c[x["b"]])
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}
    for k in LINE:
        b0, b1 = LINE[k]; res[k] = {}
        for label, val in (("beyond size", lambda x: x[k] - (b0 + b1 * math.log(x["buried_surface"]))), ("as it is", lambda x: x[k])):
            out(f"\n{k}, {label}\n{'entry':6s} {'species':30s} {'domain':10s} {'Spearman':>9s}   median at step 1, 2, 3"); rs = {}
            for p, d in T.D.items():
                I = d["I"]; r = spearman([val(x) for x in I], [x["step"] for x in I]); rs[p] = r; med = [st.median([x[k] for x in I if x["step"] == s]) if any(x["step"] == s for x in I) else float("nan") for s in (1, 2, 3)]
                out(f"{p:6s} {d['species']:30s} {d['domain']:10s} {r:9.2f}   " + "  ".join(f"{m:.3f}" for m in med))
            pos = sum(v > 1e-12 for v in rs.values()); neg = sum(v < -1e-12 for v in rs.values()); res[k][label] = dict(per_species=rs, as_predicted=pos, opposite=neg, sign_test_two_sided_p=sign(pos, neg), median=st.median(rs.values()))
            out(f"as predicted in {pos} species, opposite in {neg};  sign test p = {sign(pos, neg):.4f};  median correlation {st.median(rs.values()):.2f}")
    json.dump(res, open(os.path.join(HERE, "proteasome_descriptors_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_descriptors_test.txt"), "w").write("\n".join(L) + "\n")
