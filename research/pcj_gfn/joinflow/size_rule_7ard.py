"""The size rules of assembly order on the complete complex I (7ARD, 51 chains), scored against the order of the modules known from
experiment (Q module with the membrane arm first, N module last).  Each rule gives one assembly tree:
  pairwise size rule     interfaces in descending order of size join the parts of their two chains
  subcomplex size rule   at each step the two parts with the largest total interface between them are joined (the size of a join is
                         the sum of the sizes of the interfaces between the two parts)
Sizes: atom pairs (c1_contacts.json), and pairwise buried surface, S(a) + S(b) - S(ab), Shrake and Rupley, probe 1.4 A.
Scores of a tree, as in analyse_7ard.py: which module sets are subcomplexes of the tree, and for every triple (chain of the N core,
chain of the Q core, membrane chain) which two are together first.
  python3 size_rule_7ard.py [7ARD.cif]   ->  results/size_rule_7ARD.json   (buried surface is computed when the structure is given
                                             and kept in results/bsa_7ARD.json)"""
import sys, os, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "heldout")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
import benchmark_test as bt
d = json.load(open(os.path.join(HERE, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); I = d["interfaces"]
bp = os.path.join(HERE, "results", "bsa_7ARD.json")
if len(sys.argv) > 1 and not os.path.exists(bp):
    from Bio.PDB import MMCIFParser
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.Model import Model as M
    model = next(iter(MMCIFParser(QUIET=True).get_structure("7ARD", sys.argv[1]))); by = {c.id: c for c in model}; sr = ShrakeRupley(probe_radius=1.4, n_points=100)
    def surface(cs):
        m = M(0)
        for c in cs: m.add(c.copy())
        sr.compute(m, level="A"); return sum(a.sasa for a in m.get_atoms())
    one = {c: surface([by[c]]) for c in chains}; out = {}
    for e in I: out[e["a"] + "+" + e["b"]] = one[e["a"]] + one[e["b"]] - surface([by[e["a"]], by[e["b"]]]); print(e["a"], e["b"], round(out[e["a"] + "+" + e["b"]]), e["atom_pairs"], flush=True)
    json.dump(dict(chain_surface=one, buried_surface=out), open(bp, "w"), indent=1)
ix = lambda L: [c for c in chains if name[c] in L]
Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"]); Q = Qcore + ix(["B13"]); P = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"])
arm = ix(["PSST", "ND9", "ND7", "24 kDa", "51 kDa", "75 kDa", "TYKY", "39 kDa", "18 kDa", "13 kDa", "B8", "SDAP2", "B13", "B14", "B17.2", "B14.5a"])
sets = dict(N_core=Ncore, Q_module=Q, Q_core=Qcore, V1_V2_S1=ix(["24 kDa", "51 kDa", "75 kDa"]), peripheral_arm=arm, membrane_arm=[c for c in chains if c not in arm], N_core_plus_Q=Ncore + Q)
def describe(tree):
    cl = [frozenset(x) for x in bt.clusters_of(tree)] + [frozenset(chains)]; lca = lambda a, b: min(len(x) for x in cl if a in x and b in x); t = dict(QP_then_N=0, NQ_then_P=0, NP_then_Q=0); n = 0
    for a, q, p in itertools.product(Ncore, Qcore, P):
        x, y, z = lca(q, p), lca(a, q), lca(a, p); mn = min(x, y, z); t["QP_then_N" if x == mn else "NQ_then_P" if y == mn else "NP_then_Q"] += 1; n += 1
    # purity: the largest subcomplex made only of chains of the set, as a share of the set
    pure = {k: max([len(x) for x in cl if x <= set(v)] + [1]) / len(v) for k, v in sets.items()}
    kids = sorted((len(bt._leaves(tree[0])), len(bt._leaves(tree[1]))))
    return dict(module_is_a_subcomplex={k: frozenset(v) in cl for k, v in sets.items()}, largest_subcomplex_within_the_module_as_share=pure, order_of_three={k: v / n for k, v in t.items()}, last_join_sizes=kids)
out = {}; sizes = {"atom pairs": [(e["a"], e["b"], e["atom_pairs"]) for e in I]}
if os.path.exists(bp):
    B = json.load(open(bp))["buried_surface"]; sizes["buried surface"] = [(e["a"], e["b"], B[e["a"] + "+" + e["b"]]) for e in I]
for label, E in sizes.items():
    out[label] = {}
    for rule, f in (("pairwise size rule", bt.pairwise_rule), ("subcomplex size rule", bt.subcomplex_rule)):
        ts = f(chains, E); out[label][rule] = dict(trees=len(ts), **describe(ts[0])); print(label, rule, json.dumps(out[label][rule]), flush=True)
json.dump(out, open(os.path.join(HERE, "results", "size_rule_7ARD.json"), "w"), indent=1)
