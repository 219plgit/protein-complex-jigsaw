"""Is the difference between early and late interfaces in atom pairs per buried surface conserved in evolution?

early_late_distance_test.py found, on the 25 complexes with reported subcomplexes, that where buried surface and the number of atom
pairs within 10-12 A put two interfaces in opposite order, the pair count puts the earlier one first.  The 20S proteasome of ten
species (three archaea, one bacterium, six eukaryotes) had no part in that, and its order of assembly is known and conserved:
  step 1  alpha-alpha interfaces within a ring (the alpha ring forms first in archaea and eukaryotes);
  step 2  alpha-beta interfaces and beta-beta interfaces within a half (the beta subunits join the alpha ring);
  step 3  beta-beta interfaces between the two halves (two half-proteasomes join; last in every species, bacteria included).
For Mycobacterium, where alpha and beta join before any ring, only step 3 against the others is used.
Written before the calculation: (a) depth (atom pairs within r per A^2 of buried surface) falls from step 1 to step 3 in each species;
(b) among pairs of interfaces of different steps that the two measures put in opposite order, the pair count is right more often.

  python3 proteasome_depth_test.py   ->  proteasome_depth_test.json, proteasome_depth_test.txt"""
import os, json, statistics as st
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "proteasome_depth_features.json")))
sign = lambda a, b: min(1.0, 2 * sum(comb(a + b, k) for k in range(0, min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0
def step(d, x):
    ra, rb = d["ring"][x["a"]], d["ring"][x["b"]]; al = lambda r: r in (0, 3)
    if al(ra) and al(rb): return 1 if ra == rb else None
    if al(ra) != al(rb): return 2 if abs(ra - rb) == 1 else None
    return 2 if ra == rb else 3
L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}; R = ("4", "6", "8", "10", "12", "14", "16", "20", "24")
for p, d in D.items():
    for x in d["interfaces"]:
        x["step"] = step(d, x)
        if d["domain"] == "bacterium" and x["step"] in (1, 2): x["step"] = 2
    d["I"] = [x for x in d["interfaces"] if x["step"] and x["buried_surface"] > 0]
out("interfaces by step, median buried surface (A^2), and depth at 12 A (atom pairs within 12 A per A^2)")
out(f"{'entry':6s} {'species':30s} {'n1':>3s} {'n2':>3s} {'n3':>3s}   {'surf 1':>7s} {'surf 2':>7s} {'surf 3':>7s}   {'depth 1':>8s} {'depth 2':>8s} {'depth 3':>8s}"); res["species"] = {}
for p, d in D.items():
    g = {k: [x for x in d["I"] if x["step"] == k] for k in (1, 2, 3)}; m = lambda k, f: st.median(f(x) for x in g[k]) if g[k] else float("nan")
    res["species"][p] = dict(species=d["species"], n={k: len(g[k]) for k in g}, surface={k: m(k, lambda x: x["buried_surface"]) for k in g}, depth12={k: m(k, lambda x: x["pairs"]["12"] / x["buried_surface"]) for k in g})
    out(f"{p:6s} {d['species']:30s} {len(g[1]):3d} {len(g[2]):3d} {len(g[3]):3d}   " + " ".join(f"{m(k, lambda x: x['buried_surface']):7.0f}" for k in g) + "   " + " ".join(f"{m(k, lambda x: x['pairs']['12'] / x['buried_surface']):8.2f}" for k in g))
out("\n(a) depth of the earlier step against the later step: species where the earlier is deeper / the later is deeper"); res["depth"] = {}
out(f"{'r (A)':>6s} {'1 vs 2':>10s} {'2 vs 3':>10s} {'1 vs 3':>10s}")
for r in R:
    row = {}
    for a, b in ((1, 2), (2, 3), (1, 3)):
        e = l = 0
        for p, d in D.items():
            A = [x["pairs"][r] / x["buried_surface"] for x in d["I"] if x["step"] == a]; B = [x["pairs"][r] / x["buried_surface"] for x in d["I"] if x["step"] == b]
            if A and B: e += st.median(A) > st.median(B); l += st.median(A) < st.median(B)
        row[f"{a} vs {b}"] = (e, l)
    res["depth"][r] = row; out(f"{r:>6s} " + " ".join(f"{row[k][0]:>5d} /{row[k][1]:>3d}" for k in row))
out("\n(b) pairs of interfaces of different steps that buried surface and the pair count put in opposite order: count right / surface right")
out(f"{'r (A)':>6s} {'pairs':>6s} {'count':>6s} {'surface':>8s}   species: count / surface / tied   p over species"); res["discordant"] = {}
for r in R:
    n = c = s = 0; sc = ss = stie = 0
    for p, d in D.items():
        pc = ps = 0; I = d["I"]
        for i in range(len(I)):
            for j in range(i + 1, len(I)):
                x, y = I[i], I[j]
                if x["step"] == y["step"]: continue
                ds = x["buried_surface"] - y["buried_surface"]; dp = x["pairs"][r] - y["pairs"][r]
                if ds * dp >= 0: continue
                early = x if x["step"] < y["step"] else y
                if (early is x) == (dp > 0): pc += 1
                else: ps += 1
        n += pc + ps; c += pc; s += ps; sc += pc > ps; ss += ps > pc; stie += pc == ps
    res["discordant"][r] = dict(pairs=n, count_right=c, surface_right=s, species_count=sc, species_surface=ss, species_tied=stie, sign_test_over_species=sign(sc, ss)); out(f"{r:>6s} {n:6d} {c:6d} {s:8d}   {sc:2d} / {ss:2d} / {stie:2d}   {sign(sc, ss):.4f}")
out("\n(c) one measure as the size of an interface: pairs of interfaces of different steps where the earlier is the larger (%), all species"); res["concordance"] = {}
for k in ("buried_surface",) + R:
    ok = tot = 0
    for p, d in D.items():
        I = d["I"]; v = (lambda x: x["buried_surface"]) if k == "buried_surface" else (lambda x: x["pairs"][k])
        for i in range(len(I)):
            for j in range(i + 1, len(I)):
                x, y = I[i], I[j]
                if x["step"] == y["step"] or v(x) == v(y): continue
                tot += 1; ok += (v(x) > v(y)) == (x["step"] < y["step"])
    res["concordance"][k] = 100.0 * ok / tot; out(f"  {k if k == 'buried_surface' else 'pairs within ' + k + ' A':22s} {100.0 * ok / tot:5.1f}%  of {tot}")
json.dump(res, open(os.path.join(HERE, "proteasome_depth_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_depth_test.txt"), "w").write("\n".join(L) + "\n")
