"""The two halves of the 20S proteasome, scored separately.

The two half-proteasomes of a crystal structure are copies of one assembly with slightly different coordinates.  large_test.py and the
scripts built on it score the half that holds the first chain; here both halves of the yeast (1RYP) and the archaeal (1PMA) particle
are scored, with buried surface and with the weighted score of importance_weighted_test.py (importances from the 25 complexes), to
see how far a result depends on the half.  For each half and method: reported subcomplexes recovered, and the share of triples in
which two alpha chains come together before the beta chain.

  python3 proteasome_halves_test.py   ->  proteasome_halves_test.json, proteasome_halves_test.txt"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT, large_test as LT
if __name__ == "__main__":
    L = []; out = lambda s: (L.append(s), print(s, flush=True))[0]; res = {}; line, imp = W.learn(list(W.cases))
    for pdb in ("1RYP", "1PMA"):
        d = W.lar[pdb]; ch, rep, tests, sub = LT.setup(pdb, d, both=True); size = [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]]
        for sname, (sc, srep, stests) in sub.items():
            Es = [e for e in size if e[0] in sc and e[1] in sc]; test = next(iter(stests)); out(f"\n{pdb} {sname} (chains {' '.join(sc)}; {len(Es)} interfaces, buried surface {sum(e[2] for e in Es):.0f} A^2): recovered of {len(srep)} (share of triples with two alpha first)"); row = {}
            for label, E in (("buried surface", Es), ("weighted score", W.scored(W.interfaces(pdb, Es), line, imp))):
                for m in W.METHODS:
                    ts = CT.trees(m, sc, E); v = (sum(LT.recovered(t, srep) for t in ts) / len(ts), sum(LT.order3(t, stests[test]) for t in ts[:200]) / len(ts[:200])); row[f"{m}, {label}"] = v
                out(f"  {label:16s} " + "   ".join(f"{m}: {row[m + ', ' + label][0]:.2f} ({row[m + ', ' + label][1]:.2f})" for m in W.METHODS))
            res[f"{pdb}, {sname}"] = row
    json.dump(res, open(os.path.join(HERE, "proteasome_halves_test.json"), "w"), indent=1); open(os.path.join(HERE, "proteasome_halves_test.txt"), "w").write("\n".join(L) + "\n")
