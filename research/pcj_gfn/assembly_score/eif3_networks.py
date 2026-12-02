"""eIF3 core: every connected interface network on the five subunits, scored by the support of the three subcomplexes observed by native mass spectrometry."""
import itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ascore import score
V = ["Tif32", "Prt1", "Nip1", "Tif35", "Tif34"]; ix = {v: i for i, v in enumerate(V)}
e = lambda a, b: tuple(sorted((ix[a], ix[b])))
OBSN = [("Tif34", "Tif35"), ("Prt1", "Tif34"), ("Prt1", "Tif34", "Tif35")]; OBS = [sum(1 << ix[x] for x in o) for o in OBSN]
LIT = sorted([e("Prt1", "Tif34"), e("Tif32", "Prt1"), e("Tif35", "Tif34"), e("Tif32", "Nip1")])
AF3 = sorted(LIT + [e("Prt1", "Tif35"), e("Prt1", "Nip1"), e("Tif32", "Tif35")])
NEEDS = [(ix["Tif34"], ix["Tif35"])]   # binding dependency of the accepted model: Tif34 before Tif35
pairs = list(itertools.combinations(range(5), 2)); res = []
for k in range(4, 11):
    for E in itertools.combinations(pairs, k):
        s = score(5, list(E), OBS, NEEDS)
        if s is None: continue
        s.update(n_interfaces=k, edges=[[V[i], V[j]] for i, j in E], is_lit=sorted(E) == LIT, is_af3=sorted(E) == AF3); res.append(s)
print("connected networks", len(res)); allok = [r for r in res if r["allowed"] == 3]; print("allow all three observed subcomplexes", len(allok))
for key in ("score", "rank_score"):
    for tag in ("is_lit", "is_af3"):
        me = next(r for r in res if r[tag]); same = [r for r in res if r["n_interfaces"] == me["n_interfaces"]]
        print(key, tag, "trees", me["trees"], "supports", [round(x, 3) for x in me["supports"]], "value", round(me[key], 3),
              "| rank among all", 1 + sum(r[key] > me[key] + 1e-12 for r in res), "of", len(res),
              "| among networks with the same number of interfaces", 1 + sum(r[key] > me[key] + 1e-12 for r in same), "of", len(same), "| allowed all 3 among same:", sum(r["allowed"] == 3 for r in same))
for k in range(4, 11):
    same = [r for r in res if r["n_interfaces"] == k]; print(k, "interfaces:", len(same), "networks,", sum(r["allowed"] == 3 for r in same), "allow all three; best score", round(max(r["score"] for r in same), 3), "median", round(sorted(r["score"] for r in same)[len(same) // 2], 3))
json.dump(res, open(os.path.join(HERE, "eif3_networks.json"), "w"))
