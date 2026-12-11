"""Can the size of an interface be measured better by taking its roughness and depth into account, or its context?

Buried surface is an area that follows the relief of the interface.  Other measures of size, each used in place of it by the three
methods on the 25 complexes with reported subcomplexes (shape3d_features.json, distance_features.json):
  footprint               the area the interface region covers on its least-squares plane (a flat measure: relief removed);
  buried surface x rugosity   the area weighted once more by its relief;
  volume                  footprint x the depth over which the two chains interdigitate;
  atoms of the region     the atoms of the two chains within 5 A of the partner;
  atom pairs within 12 A  a measure in depth: the atoms behind those in contact count.
With STRUCTURES_DIR, one more for the subcomplex size rule: the surface that two subcomplexes really bury between them,
S(X) + S(Y) - S(X and Y together), in place of the sum over their interfaces; where an atom is covered by two partners the sum counts
it twice.  The surfaces are kept in size_concept_surfaces.json.

  python3 size_concept_test.py [STRUCTURES_DIR]   ->  size_concept_test.json, size_concept_test.txt"""
import os, sys, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
import importance_weighted_test as W, composition_test as CT, benchmark_test as B
ld = lambda f: json.load(open(os.path.join(HERE, f))); SH = ld("shape3d_features.json"); DI = ld("distance_features.json"); ind = set(ld("independent_networks.json")); P = list(W.cases)
for p in P:
    f1 = {frozenset((x["a"], x["b"])): x for x in SH[p]}; f2 = {frozenset((x["a"], x["b"])): x for x in DI[p]}
    for x in W.cases[p]["I"]: k = frozenset((x["a"], x["b"])); x["sh"] = f1[k]; x["p12"] = f2[k]["pairs_12"]
SIZES = {"buried surface": lambda x: x["s"], "footprint": lambda x: x["sh"]["projected_area"], "buried surface x rugosity": lambda x: x["s"] * x["sh"]["rugosity"], "volume (footprint x depth)": lambda x: x["sh"]["projected_area"] * x["sh"]["interdigitation"],
         "atoms of the region": lambda x: x["sh"]["atoms"], "atom pairs within 12 A": lambda x: x["p12"]}
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}
    out(f"reported subcomplexes recovered of 66 (21 complexes + 4 complexes)\n{'size of an interface':30s}" + "".join(f"{m:>26s}" for m in W.METHODS))
    for k, fn in SIZES.items():
        t = {m: [0.0, 0.0] for m in W.METHODS}
        for p in P:
            c = W.cases[p]; E = [(x["a"], x["b"], max(fn(x), 1e-6)) for x in c["I"]]
            for m in W.METHODS: ts = CT.trees(m, c["ch"], E); t[m][p in ind] += sum(c["score"](tr) for tr in ts) / len(ts)
        res[k] = t; out(f"{k:30s}" + "".join(f"{sum(t[m]):>12.1f} ({t[m][0]:.1f} + {t[m][1]:.1f})" for m in W.METHODS))
    if len(sys.argv) > 1:
        from Bio.PDB import MMCIFParser
        from pcjigsaw.contacts import _surface
        cp = os.path.join(HERE, "size_concept_surfaces.json"); cache = json.load(open(cp)) if os.path.exists(cp) else {}; files = {**{p: d["file"] for p, d in ld("bsa_tables.json").items()}, **{p: d["file"] for p, d in ld("independent_networks.json").items()}}
        t = [0.0, 0.0]; t0 = [0.0, 0.0]; diff = []
        for p in P:
            c = W.cases[p]; E = [(x["a"], x["b"], x["s"]) for x in c["I"]]; by = None; cc = cache.setdefault(p, {})
            def S_(X):
                global by
                k = "|".join(sorted(X))
                if k not in cc:
                    if by is None: by = {ch.id: ch for ch in next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sys.argv[1], files[p]))))}
                    cc[k] = _surface([by[x] for x in sorted(X)])
                return cc[k]
            by = None; join = lambda X, Y: max(S_(X) + S_(Y) - S_(X | Y), 1e-6)
            ts = B.subcomplex_rule(c["ch"], E, join, CT.TOL)[:CT.CAP]; v = sum(c["score"](tr) for tr in ts) / len(ts); t[p in ind] += v
            ts0 = CT.trees("subcomplex size rule", c["ch"], E); v0 = sum(c["score"](tr) for tr in ts0) / len(ts0); t0[p in ind] += v0; diff.append((p, v0, v)); json.dump(cache, open(cp, "w")); print(p, round(v0, 2), "->", round(v, 2), flush=True)
        res["subcomplex rule, surface really buried between subcomplexes"] = dict(total=t, sum_over_interfaces=t0, per_complex=diff)
        out(f"\nsubcomplex size rule with the surface really buried between two subcomplexes: {sum(t):.1f} ({t[0]:.1f} + {t[1]:.1f});  with the sum over their interfaces: {sum(t0):.1f} ({t0[0]:.1f} + {t0[1]:.1f})")
        out("complexes that change: " + (", ".join(f"{p} {a:.1f} -> {b:.1f}" for p, a, b in diff if abs(a - b) > 1e-6) or "none"))
    json.dump(res, open(os.path.join(HERE, "size_concept_test.json"), "w"), indent=1); open(os.path.join(HERE, "size_concept_test.txt"), "w").write("\n".join(L) + "\n")
