"""7ARC: candidate interface networks with a known share of native interfaces, scored by the support of the subcomplexes known from experiment.
python decoys_7arc.py PART(0|1)   -> decoys_7arc_PART.json"""
import csv, sys, os, random, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ascore import score
part = int(sys.argv[1])
rows = list(csv.DictReader(open(os.path.join(HERE, "7arc_contacts_annotated.csv"))))
name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
idx = {name[c]: i for i, c in enumerate(sorted(name))}; n = len(idx)
NAT = sorted({tuple(sorted((idx[r["protein_a"]], idx[r["protein_b"]]))) for r in rows}); NON = [p for p in itertools.combinations(range(n), 2) if p not in set(NAT)]
MOD = {"Q module": ["ND7", "ND9", "PSST", "TYKY", "B13"], "Q core": ["ND7", "ND9", "PSST", "TYKY"], "NDUFS2-NDUFS3": ["ND7", "ND9"],
       "NDUFS2-NDUFS3-NDUFA5": ["ND7", "ND9", "B13"], "NDUFS7-NDUFS8": ["PSST", "TYKY"], "N module core": ["51 kDa", "24 kDa", "75 kDa", "B8"],
       "NDUFV1-NDUFV2": ["51 kDa", "24 kDa"], "NDUFV1-NDUFV2-NDUFS1": ["51 kDa", "24 kDa", "75 kDa"], "NDUFS1-NDUFA2": ["75 kDa", "B8"], "NDUFA6-NDUFAB1": ["B14", "SDAP2"]}
OBS = [sum(1 << idx[x] for x in v) for v in MOD.values()]
out = os.path.join(HERE, f"decoys_7arc_{part}.json"); res = json.load(open(out)) if os.path.exists(out) else []
done = {(r["kind"], r["k"], r["rep"]) for r in res}
jobs = [("native", 0, 0)] if part == 0 else []
for kind, ks, reps in (("removed", (2, 5, 9, 14), 24), ("replaced", (2, 5, 9, 14, 18, 23, 28), 24), ("added", (2, 5, 9, 14), 12), ("replaced", (32, 37, 46), 12)):
    for k in ks:
        for rep in range(reps):
            if rep % 2 == part: jobs.append((kind, k, rep))
for kind, k, rep in jobs:
    if (kind, k, rep) in done: continue
    rng = random.Random(f"{kind}-{k}-{rep}"); s = None
    for attempt in range(200):
        E = list(NAT)
        if kind in ("replaced", "removed"): E = rng.sample(NAT, len(NAT) - k)
        if kind in ("replaced", "added"): E = E + rng.sample(NON, k)
        s = score(n, E, OBS)
        if s is not None: break
    if s is None: continue
    kept = len(set(E) & set(NAT)); s.update(kind=kind, k=k, rep=rep, n_interfaces=len(E), native_kept=kept, precision=kept / len(E), recall=kept / len(NAT)); s["trees"] = str(s["trees"])
    res.append(s); json.dump(res, open(out, "w"))
    print(kind, k, rep, round(s["score"], 4), round(s["rank_score"], 3), s["allowed"], flush=True)
