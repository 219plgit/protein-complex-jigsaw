"""Sensitivity of the nine pilot complexes to the interface scores (pcjigsaw.analyse.sensitivity).  All interfaces come from one
structure, so there is one uncertainty gamma.  For every reference intermediate: its support with equal weighting and with
scores (atom pairs at 5 A, from ss_score.json), the range of the support when every score may be off by 20%, 50% and 100%, and
the largest gamma up to which the support stays on the same side of equal weighting.
python pilot_sensitivity.py -> pilot_sensitivity.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from pcjigsaw.analyse import Model, _Engine, sensitivity
QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
data = json.load(open(os.path.join(HERE, "ss_score.json"))); out = {}
print(f"{'complex':8s}{'chains':>7s}{'interfaces':>11s}{'loops':>6s}  {'intermediate':13s}{'equal':>7s}{'scores':>8s}   range at 20%     at 50%      at 100%    same side up to")
for pdb, qs in QUERY.items():
    d = data[pdb]; names = d["chains"]; edges = [(names[e["i"]], names[e["j"]]) for e in d["interfaces"]]
    model = Model(names, edges, scores={frozenset(e): x["atom_pairs"] for e, x in zip(edges, d["interfaces"])}); eng = _Engine(model); tot = eng.modular()["F"][eng.full]
    rows = []
    for q in qs:
        v = sensitivity(model, [], [list(q)], steps=11); r = v["intermediates"][0]; g = v["grid"]
        equal = eng.modular_support(eng.mask(list(q)))[0] / tot; s = r["support_with_scores"]; lo = [x[0] for x in r["lower"]]; hi = [x[0] for x in r["upper"]]
        side = None
        if abs(s - equal) > 1e-9:
            ok = [g[i] for i in range(len(g)) if all((lo[k] > equal) if s > equal else (hi[k] < equal) for k in range(i + 1))]; side = max(ok) if ok else None
        row = dict(intermediate=q, equal_weighting=equal, with_scores=s, range_20=[lo[2], hi[2]], range_50=[lo[5], hi[5]], range_100=[lo[10], hi[10]],
                   enriched=None if abs(s - equal) < 1e-9 else bool(s > equal), same_side_up_to_gamma=side, search=v["search"]); rows.append(row)
        f = lambda p: f"{p[0]:.2f}-{p[1]:.2f}"
        print(f"{pdb:8s}{len(names):7d}{len(edges):11d}{d['loops']:6d}  {q:13s}{equal:7.3f}{s:8.3f}   {f(row['range_20']):>10s}  {f(row['range_50']):>10s}  {f(row['range_100']):>10s}    " + ("score-independent" if row["enriched"] is None else f"{side}"))
    out[pdb] = dict(chains=names, interfaces=len(edges), loops=d["loops"], trees=tot, intermediates=rows)
json.dump(out, open(os.path.join(HERE, "pilot_sensitivity.json"), "w"), indent=1)
