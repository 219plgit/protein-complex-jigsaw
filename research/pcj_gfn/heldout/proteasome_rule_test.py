"""The yeast 20S half-proteasome with one piece of functional evidence entered as a rule.

Evidence: the alpha ring is the template on which the beta subunits assemble (Tomko and Hochstrasser 2013).  Entered as binding
dependencies: every alpha subunit before every beta subunit (49 dependencies), so that a beta subunit is only found in a subcomplex
that holds the complete alpha ring.  What the rule leaves open is the order of the beta subunits.  Known from experiment: beta2, beta3
and beta4 are added first (the intermediate with the alpha ring and these three), and beta7 is last.
Question, fixed before the calculation: with the rule entered, where do the exact supports place (1) alpha ring + beta2 + beta3 + beta4
among the alpha ring with any three beta subunits, and (2) beta7 among the seven candidates for the last beta subunit?  With equal
trees, with the weight of the article and with the join weight "time"; interface size = buried surface, and atom pairs.
Chains of 1RYP: A-G = alpha1-7, H-N = beta1-7 (large_networks.json).

  python3 proteasome_rule_test.py   ->  proteasome_rule_test.json, proteasome_rule_test.txt"""
import sys, os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, analyse
d = json.load(open(os.path.join(HERE, "large_networks.json")))["1RYP"]; alpha = list("ABCDEFG"); beta = list("HIJKLMN"); half = alpha + beta; bname = {c: f"beta{i + 1}" for i, c in enumerate(beta)}
I = [e for e in d["interfaces"] if e["a"] in half and e["b"] in half]; deps = [(a, b) for a in alpha for b in beta]; L = []; res = {}
def out(x): L.append(x); print(x, flush=True)
three = [list(c) for c in itertools.combinations(beta, 3)]; six = [[b for b in beta if b != last] for last in beta]; one = [[b] for b in beta]
for col in ("buried_surface", "atom_pairs"):
    sc = {frozenset((e["a"], e["b"])): e[col] for e in I}
    for label, kw in (("equal trees", dict()), ("weight of the article", dict(scores=sc)), ("join weight time", dict(scores=sc, join_weight="time"))):
        if label == "equal trees" and col != "buried_surface": continue
        m = Model(half, [(e["a"], e["b"]) for e in I], dependencies=deps, **kw); o = analyse(m, None, [alpha + x for x in one + three + six]); key = "support_with_scores" if kw else "support"
        sup = [x["modular"].get(key, x["modular"]["support"]) for x in o["intermediates"]]; s1, s3, s6 = sup[:7], sup[7:7 + len(three)], sup[7 + len(three):]
        t234 = three.index(["I", "J", "K"]); rank3 = 1 + sum(1 for v in s3 if v > s3[t234] + 1e-12); last = {bname[b]: v for b, v in zip(beta, s6)}; first = {bname[b]: v for b, v in zip(beta, s1)}; rank7 = 1 + sum(1 for v in s6 if v > s6[6] + 1e-12)
        best3 = max(range(len(three)), key=lambda i: s3[i])
        res[f"{col}, {label}"] = dict(assembly_trees=o["modular"]["assembly_trees"], support_ring_beta2_beta3_beta4=s3[t234], rank_among_three_beta=rank3, of=len(three), best_three=[bname[b] for b in three[best3]], best_three_support=s3[best3],
                                      probability_that_each_beta_is_first=first, probability_that_each_beta_is_last=last, rank_of_beta7_as_last=rank7)
        out(f"{col:15s} {label:22s} trees {o['modular']['assembly_trees']}: ring + beta2,3,4 support {s3[t234]:.4f}, rank {rank3} of {len(three)} (best: {'+'.join(bname[b] for b in three[best3])} {s3[best3]:.4f}); "
            f"beta7 last {last['beta7']:.3f}, rank {rank7} of 7; last: " + " ".join(f"{k[4:]}:{v:.3f}" for k, v in last.items()) + "; first: " + " ".join(f"{k[4:]}:{v:.3f}" for k, v in first.items()))
json.dump(res, open(os.path.join(HERE, "proteasome_rule_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_rule_test.txt"), "w").write("\n".join(L) + "\n")
