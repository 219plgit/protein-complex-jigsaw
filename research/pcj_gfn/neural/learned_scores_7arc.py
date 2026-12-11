"""The learned score of learned_join_weight.py for the 46 interfaces of 7ARC, for train_recursive.py --scores.

The descriptors of each interface come from pcjigsaw.contacts.chain_interfaces(7ARC.cif, descriptors=True); they are taken beyond size
and standardised within the complex as in ../heldout/importance_weighted_test.py, with the size lines of the 25 complexes, and
combined with the six weights learned from all 25 complexes (../heldout/learned_join_weight.json): score = exp(sum_k theta_k z_k).
7ARC and complex I had no part in the learning.
  python3 learned_scores_7arc.py STRUCTURES_DIR   ->  learned_7arc.json  ({"scores": {"chainA+chainB": score}, ...})"""
import sys, os, json, math, csv, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "..", "heldout"); sys.path.insert(0, H); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from pcjigsaw.contacts import chain_interfaces
import importance_weighted_test as W
NAME = {"apolar fraction": "apolar_fraction", "hot-spot fraction": "hot_spot_fraction", "uncharged fraction": "uncharged_fraction", "hydrogen-bond density": "hbond_density", "least compact chain": "least_compact_chain"}
if __name__ == "__main__":
    chains, rows = chain_interfaces(os.path.join(sys.argv[1], "7ARC.cif"), descriptors=True); line, imp = W.learn(list(W.cases)); th = json.load(open(os.path.join(H, "learned_join_weight.json")))["learned from all 25"]
    ref = {frozenset((r["chain_a"], r["chain_b"])) for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "results", "7arc_contacts_annotated.csv")))}; got = {frozenset((r["chain_a"], r["chain_b"])) for r in rows}
    assert ref == got, (len(ref), len(got), [sorted(x) for x in ref ^ got][:5])
    I = [dict(a=r["chain_a"], b=r["chain_b"], s=max(r["buried_surface"], 1e-6), **{k: r[v] for k, v in NAME.items()}) for r in rows]
    E = W.scored(I, line, th); Ef = W.scored(I, line, imp)
    out = dict(weights=th, fixed_importances=imp, scores={a + "+" + b: v for a, b, v in E}, fixed_scores={a + "+" + b: v for a, b, v in Ef}, buried_surface={x["a"] + "+" + x["b"]: x["s"] for x in I})
    json.dump(out, open(os.path.join(HERE, "learned_7arc.json"), "w"), indent=1); v = sorted(out["scores"].values()); print(len(rows), "interfaces; learned scores from", f"{v[0]:.3g}", "to", f"{v[-1]:.3g}", "median", f"{v[len(v) // 2]:.3g}")
