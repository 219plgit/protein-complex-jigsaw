"""Same single-interface removals on 7ARC with every score set to zero (all trees equally likely), so that the effect of an
interface's position in the network is separated from the effect of its score, which is derived from its size."""
import sys, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "incomplete_evidence.py")).read()
exec(src[:src.index("out_f = os.path.join")])
def solve0(keep):
    if not connected(keep): return None
    P0 = Problem(*build(keep, False)); return dict(reach={int(m): float(v) for m, v in P0.exact_reach().items() if m != P0.full})
f = os.path.join(HERE, "incomplete_7arc_equal.json"); out = json.load(open(f)) if os.path.exists(f) else {}
allk = list(range(len(E))); ref = solve0(allk)
for k in allk:
    if str(k) in out: continue
    cur = solve0([q for q in allk if q != k]); out[str(k)] = dict(interface=E[k][3], atom_pairs=E[k][2], bridge=cur is None, **(shift(ref, cur) if cur else {}))
    json.dump(out, open(f, "w"), indent=1); print(k, out[str(k)], flush=True)
print("DONE")
