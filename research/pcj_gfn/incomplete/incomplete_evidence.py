"""How does the exact answer on 7ARC change when structural evidence is incomplete?
(1) Each of the 46 interfaces is removed in turn; (2) interfaces are removed cumulatively, smallest first, largest first and at random.
For every reduced network the exact calculation is repeated: can the complex still assemble, how many assembly trees remain,
and how far do the supports of intermediates move. Interface size = atom pairs within 5 A (released contact table)."""
import sys, os, csv, math, json, random
HERE = os.path.dirname(os.path.abspath(__file__))
# common_v2.py (exact recursion) is in ../neural in the released archive; needs numpy and PyTorch
RR = next((d for d in (os.path.join(HERE, "..", x) for x in ("neural", "neural_rerun")) if os.path.exists(os.path.join(d, "common_v2.py"))), None)
if RR is None: sys.exit("common_v2.py not found: keep this folder next to the folder neural/ of the archive")
sys.path.insert(0, RR)
import numpy as np
from common_v2 import Problem
# contact table of 7ARC: the copy next to this script, or the one in a clone of the repository (PCJ_RESEARCH=<clone>/research)
CSV = next((f for f in (os.path.join(HERE, "7arc_contacts_annotated.csv"), os.path.join(os.environ.get("PCJ_RESEARCH", ""), "results", "7arc_contacts_annotated.csv")) if os.path.exists(f)), None)
if CSV is None: sys.exit("7arc_contacts_annotated.csv not found next to this script or under $PCJ_RESEARCH/results")
rows = list(csv.DictReader(open(CSV)))
chains = sorted({r["chain_a"] for r in rows} | {r["chain_b"] for r in rows}); idx = {c: i for i, c in enumerate(chains)}; n = len(chains)
vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
E = [(idx[r["chain_a"]], idx[r["chain_b"]], int(r["atom_pairs"]), r["protein_a"] + "-" + r["protein_b"], r["chain_a"] + r["chain_b"]) for r in rows]
def build(keep, weighted=True):
    adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
    for k in keep:
        i, j, ap, _, _ = E[k]; adj[i, j] = adj[j, i] = 1
        if weighted: W[i, j] = W[j, i] = float(np.clip((math.log1p(ap) - mean) / sd, -1.5, 1.5))     # scores keep their original standardisation
    return adj, W
def connected(keep):
    nb = [0] * n
    for k in keep: i, j = E[k][0], E[k][1]; nb[i] |= 1 << j; nb[j] |= 1 << i
    seen = 1; todo = [0]
    while todo:
        x = nb[todo.pop()] & ~seen
        while x: q = x & -x; x -= q; seen |= q; todo.append(q.bit_length() - 1)
    return seen == (1 << n) - 1
def solve(keep):
    if not connected(keep): return None
    P = Problem(*build(keep)); P0 = Problem(*build(keep, False)); r = P.exact_reach()
    return dict(logZ=float(P.logZ[P.full]), log_count=float(P0.logZ[P0.full]), subcomplexes=len(P.logZ) - n, reach={int(m): float(v) for m, v in r.items() if m != P.full})
def shift(ref, cur):
    """How far the supports of intermediates move: half the summed absolute change, relative to the reference total; and the largest single change."""
    keys = set(ref["reach"]) | set(cur["reach"]); d = [abs(ref["reach"].get(m, 0.0) - cur["reach"].get(m, 0.0)) for m in keys]
    top = sorted(ref["reach"], key=lambda m: -ref["reach"][m])[:20]
    return dict(support_shift=float(0.5 * sum(d) / sum(ref["reach"].values())), max_change=float(max(d)), top20_kept=len(set(top) & set(sorted(cur["reach"], key=lambda m: -cur["reach"][m])[:20])))
out_f = os.path.join(HERE, "incomplete_7arc.json"); out = json.load(open(out_f)) if os.path.exists(out_f) else {}
allk = list(range(len(E)))
if "reference" not in out:
    ref = solve(allk); out["reference"] = {k: v for k, v in ref.items() if k != "reach"}; json.dump(ref["reach"], open(os.path.join(HERE, "ref_reach.json"), "w")); json.dump(out, open(out_f, "w"), indent=1)
ref = dict(out["reference"], reach={int(k): v for k, v in json.load(open(os.path.join(HERE, "ref_reach.json"))).items()})
out.setdefault("single", {})
for k in allk:                                         # (1) one interface removed
    if str(k) in out["single"]: continue
    i, j, ap, name, cc = E[k]; deg = lambda v: sum(1 for q in allk if v in E[q][:2])
    cur = solve([q for q in allk if q != k]); rec = dict(interface=name, chains=cc, atom_pairs=ap, degree_min=min(deg(i), deg(j)), bridge=cur is None)
    if cur: rec.update(d_log_count=cur["log_count"] - ref["log_count"], d_logZ=cur["logZ"] - ref["logZ"], subcomplexes_lost=ref["subcomplexes"] - cur["subcomplexes"], **shift(ref, cur))
    out["single"][str(k)] = rec; json.dump(out, open(out_f, "w"), indent=1); print(k, rec, flush=True)
out.setdefault("cumulative", {})
orders = {"smallest_first": sorted(allk, key=lambda k: E[k][2]), "largest_first": sorted(allk, key=lambda k: -E[k][2])}
for s in range(3): o = allk[:]; random.Random(100 + s).shuffle(o); orders[f"random_{s}"] = o
for name, order in orders.items():                     # (2) interfaces removed one after another until the complex can no longer assemble
    if name in out["cumulative"]: continue
    keep = allk[:]; steps = []
    for t, k in enumerate(order, 1):
        keep = [q for q in keep if q != k]; cur = solve(keep) if t in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30) or not connected(keep) else "skip"
        if cur is None: steps.append(dict(removed=t, assembles=False, last_removed=E[k][3], atom_pairs=E[k][2])); break
        if cur != "skip": steps.append(dict(removed=t, assembles=True, log_count=cur["log_count"], subcomplexes=cur["subcomplexes"], **shift(ref, cur)))
    out["cumulative"][name] = steps; json.dump(out, open(out_f, "w"), indent=1); print(name, steps[-1], flush=True)
print("DONE")
