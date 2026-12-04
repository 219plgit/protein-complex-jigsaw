"""Assembly pathways up to symmetry (pcjigsaw.analyse.symmetry; Supplementary Section S7).
Haemoglobin from the interfaces of PDB 2QSP, and idealised networks of rings that show how the reduction grows with the number
of symmetries.   python symmetry_examples.py -> symmetry_examples.json"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..", ".."); sys.path.insert(0, os.path.join(ROOT, "src"))
from pcjigsaw.analyse import Model, read_model, symmetry
out = {}
m = read_model(os.path.join(ROOT, "examples", "analyse", "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs")
v = symmetry(m, [["A", "C"], ["B", "D"]]); out["haemoglobin 2QSP"] = v
print(f"haemoglobin (PDB 2QSP): {v['symmetries']} symmetries, {v['assembly_trees']} assembly trees, {v['trees_up_to_symmetry']} up to symmetry")
for r in v["classes"]:
    print(f"   {'+'.join(r['subunits']):5s} copies {len(r['copies'])}  equal weights: one copy {r['support_one_copy']:.3f}, any copy {r['support_any_copy']:.3f}   "
          f"with scores: one copy {r['support_one_copy_with_scores']:.3f}, any copy {r['support_any_copy_with_scores']:.3f}")
rows = []
def show(label, names, edges, same, classes=None, sub=None):
    t = time.time(); v = symmetry(Model(names, edges), same, interface_classes=classes, subcomplexes=[sub] if sub else ())
    r = dict(label=label, subunits=len(names), symmetries=v["symmetries"], assembly_trees=v["assembly_trees"], up_to_symmetry=v["trees_up_to_symmetry"], reduction=v["reduction"])
    if sub: c = v["classes"][0]; r.update(subcomplex="+".join(sub), copies=len(c["copies"]), one_copy=c["support_one_copy"], any_copy=c["support_any_copy"])
    rows.append(r); print(f"{label:52s} subunits {len(names):2d}  symmetries {v['symmetries']:3d}  trees {v['assembly_trees']:>16,d}  up to symmetry {v['trees_up_to_symmetry']:>14,d}  "
                          f"reduction {v['reduction']:6.2f}" + (f"   {r['subcomplex']}: one copy {r['one_copy']:.3f}, any copy {r['any_copy']:.3f}" if sub else "") + f"   ({time.time() - t:.1f} s)")
names = list("ABCD")
show("homotetramer with three kinds of interface", names, list(itertools.combinations(names, 2)), [names],
     {frozenset("AB"): "p", frozenset("CD"): "p", frozenset("AC"): "q", frozenset("BD"): "q", frozenset("AD"): "r", frozenset("BC"): "r"})
for n in (6, 7, 12):
    names = [f"s{i + 1}" for i in range(n)]; show(f"ring of {n} identical subunits", names, [(names[i], names[(i + 1) % n]) for i in range(n)], [names], sub=names[:2])
for n in (3, 5, 7):
    a = [f"a{i + 1}" for i in range(n)]; b = [f"b{i + 1}" for i in range(n)]; e = []; cl = {}
    for i in range(n):
        for x, c in (((a[i], a[(i + 1) % n]), "ring"), ((b[i], b[(i + 1) % n]), "ring"), ((a[i], b[i]), "stack")): e.append(x); cl[frozenset(x)] = c
    show(f"two stacked rings of {n} identical subunits", a + b, e, [a + b], cl, sub=a[:2])
n = 7; a = [f"a{i + 1}" for i in range(n)]; b = [f"b{i + 1}" for i in range(n)]; e = []; cl = {}
for i in range(n):
    for x, c in (((a[i], a[(i + 1) % n]), "aa"), ((b[i], b[(i + 1) % n]), "bb"), ((a[i], b[i]), "ab1"), ((a[i], b[(i + 1) % n]), "ab2")): e.append(x); cl[frozenset(x)] = c
show("ring of seven alpha on a ring of seven beta", a + b, e, [a, b], cl, sub=a[:2])
out["idealised networks"] = rows
for k in out["haemoglobin 2QSP"]: pass
json.dump(out, open(os.path.join(HERE, "symmetry_examples.json"), "w"), indent=1, default=str)
