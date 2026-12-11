"""Several clocks: one for each module of the interface network, and one for the joins between modules.

Between the join weight "time" (a clock in every subcomplex) and one clock for the whole complex (single_clock.py) lies a clock for
each assembly line.  The chains are first divided into modules: the communities of the interface network weighted by buried surface
(greedy modularity, networkx; no parameter).  A join between two parts that lie in the same module is made at the step of that module:
the number of its chains minus the number of its parts, plus one.  A join that links chains of different modules is made at the step of
the whole complex.  Its log weight is the sum of the standardised scores of the interfaces it closes divided by its step, as before.
The step depends only on the current set of parts, so the recursion of the article applies.  With one module this is the single clock.
Reported: the most probable history (exact up to nine chains, beam search above), on the sets of single_clock.py.

  python3 module_clocks.py   ->  module_clocks.json, module_clocks.txt"""
import sys, os, json, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import benchmark_test as B
BEAM = 400; KEEP = 12

def quant(E, tol):
    if not tol: return E
    v = sorted(set(s for _, _, s in E), reverse=True); groups = []
    for x in v:
        if groups and x >= groups[-1][0] * (1 - tol): groups[-1].append(x)
        else: groups.append([x])
    m = {x: sum(g) / len(g) for g in groups for x in g}; return [(a, b, m[s]) for a, b, s in E]

def transform(E, how):
    s = [x for _, _, x in E]; n = len(s)
    if how == "standardised":
        x = [math.log1p(v) for v in s]; mu = sum(x) / n; sd = max(math.sqrt(sum((q - mu) ** 2 for q in x) / n), 1.0); f = [max(-1.5, min(1.5, (q - mu) / sd)) for q in x]
    else: mu = sum(s) / n; f = [v / mu for v in s]
    return [(a, b, q) for (a, b, _), q in zip(E, f)]

def modules_of(chains, E_size):
    import networkx as nx
    from networkx.algorithms.community import greedy_modularity_communities
    g = nx.Graph(); g.add_nodes_from(chains)
    for x, y, w in E_size: g.add_edge(x, y, weight=float(w))
    return [sorted(c) for c in greedy_modularity_communities(g, weight="weight")]

def best_histories(chains, E, beam=None, modules=None):
    """Trees of the most probable histories (ties kept, at most KEEP).  States: sets of parts (bitmasks)."""
    idx = {c: i for i, c in enumerate(chains)}; n = len(chains); edges = [(idx[a], idx[b], s) for a, b, s in E]
    mm = [sum(1 << idx[c] for c in mod) for mod in (modules or [chains])]
    def step(parts, a, b):
        u = a | b
        for m in mm:
            if u & m == u: return bin(m).count("1") - sum(1 for p in parts if p & m == p) + 1
        return n - len(parts) + 1
    states = {frozenset(1 << i for i in range(n)): (0.0, [tuple((1 << i, frozenset([chains[i]])) for i in range(n))])}
    for t in range(1, n):
        new = {}
        for parts, (score, forests) in states.items():
            of = {}
            for m in parts:
                for i in range(n):
                    if m >> i & 1: of[i] = m
            tot = {}
            for i, j, s in edges:
                a, b = of[i], of[j]
                if a != b: k = (a, b) if a < b else (b, a); tot[k] = tot.get(k, 0.0) + s
            for (a, b), c in tot.items():
                key = (parts - {a, b}) | {a | b}; sc = score + c / step(parts, a, b); old = new.get(key)
                if old is not None and old[0] > sc + 1e-9: continue
                fs = []
                for f in forests:
                    d = dict(f); fs.append(tuple(sorted([(m, tr) for m, tr in d.items() if m not in (a, b)] + [(a | b, (d[a], d[b]))], key=lambda x: x[0])))
                if old is None or sc > old[0] + 1e-9: new[key] = (sc, fs[:KEEP])
                else:
                    have = set(old[1]); new[key] = (old[0], (old[1] + [f for f in fs if f not in have])[:KEEP])
        if beam and len(new) > beam:
            cut = sorted((v[0] for v in new.values()), reverse=True)[beam - 1]; new = {k: v for k, v in new.items() if v[0] >= cut - 1e-9}
            if len(new) > 3 * beam: new = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:beam])
        states = new
    (score, forests), = states.values(); canon = lambda t: t if isinstance(t, frozenset) else frozenset((canon(t[0]), canon(t[1]))); seen = set(); out = []
    for f in forests:
        tr = f[0][1]; k = canon(tr)
        if k not in seen: seen.add(k); out.append(tr)
    return out, score

if __name__ == "__main__":
    L = []; res = {}
    def out(x): L.append(x); print(x, flush=True)
    HOW = ("standardised",)
    # --- the 21 complexes
    bt = json.load(open(os.path.join(HERE, "benchmark_test.json"))); bsa = json.load(open(os.path.join(HERE, "bsa_tables.json")))
    pilot = json.load(open(os.path.join(HERE, "..", "composition", "ss_score.json"))); held = json.load(open(os.path.join(HERE, "networks.json"))); Tb = {}
    for p, d in pilot.items(): Tb[p] = (list(d["chains"]), [(d["chains"][e["i"]], d["chains"][e["j"]], e["atom_pairs"]) for e in d["interfaces"]])
    for p, (f, use) in B.HELD.items():
        d = held[f]; ch = [c for c in d["chains"] if use is None or c in use]; Tb[p] = (ch, [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"] if e["a"] in ch and e["b"] in ch])
    for p, d in json.load(open(os.path.join(HERE, "benchmark_networks.json"))).items(): Tb[p] = (list(d["chains"]), [(e["a"], e["b"], e["atom_pairs"]) for e in d["interfaces"]])
    Tb = {p: v for p, v in Tb.items() if p in B.REPORTED}; res["21 complexes"] = {}
    for label, tol in (("atom pairs", 0.0), ("buried surface", 0.02)):
        for how in HOW:
            tot = perf = 0.0; per = {}; nmod = {}
            for pdb, (chains, E) in Tb.items():
                if label == "buried surface": E = [(e["a"], e["b"], e["buried_surface"]) for e in bsa[pdb]["interfaces"]]
                ts, _ = best_histories(chains, transform(quant(E, tol), how), modules=modules_of(chains, E)); nmod[pdb] = len(modules_of(chains, E)); rep = B.REPORTED[pdb]; kind = B.KIND.get(pdb, {c: c for c in chains}); sc = [B.score(B.clusters_of(t), rep, kind) for t in ts]
                per[pdb] = sum(s[1] for s in sc) / len(sc); tot += per[pdb]; perf += sum(s[1] == s[2] for s in sc) / len(sc)
            ref = bt[label]["totals"]; res["21 complexes"][f"{label}, {how}"] = dict(recovered=tot, perfect=perf, per_complex=per, modules=nmod)
            out(f"21 complexes, {label:15s} module clocks, {how:13s}: {tot:5.2f}/52 (perfect {perf:.2f})   | subcomplex size rule {ref['subcomplex size rule']['recovered']:.2f}, PCJ with time {ref['PCJ with time, most probable']['recovered']:.2f}, PCJ {ref['PCJ, most probable']['recovered']:.2f}")
    # --- the four complexes of Marsh et al.
    import independent_test as I4
    from heldout_test import SETS
    net = json.load(open(os.path.join(HERE, "independent_networks.json"))); it = json.load(open(os.path.join(HERE, "independent_test.json"))); res["4 complexes"] = {}
    for col, tol in (("atom_pairs", 0.0), ("buried_surface", 0.02)):
        for how in HOW:
            tot = 0.0; per = {}
            for pdb, d in net.items():
                chains = d["chains"]; E = [(e["a"], e["b"], e[col]) for e in d["interfaces"]]; _, _, _, kind, reported = SETS[pdb]
                ts, _ = best_histories(chains, transform(quant(E, tol), how), beam=None if len(chains) <= 9 else BEAM, modules=modules_of(chains, E)); per[pdb] = sum(I4.score(B.clusters_of(t), reported, kind, chains) for t in ts) / len(ts); tot += per[pdb]
            ref = it[col]["totals"]; res["4 complexes"][f"{col}, {how}"] = dict(recovered=tot, per_complex=per)
            out(f"4 complexes,  {col:15s} module clocks, {how:13s}: {tot:5.2f}/14   {per}   | subcomplex size rule {ref['subcomplex size rule']:.2f}, PCJ with time {ref['PCJ with time, most probable']:.2f}, PCJ {ref['PCJ, most probable']:.2f}")
    # --- polymerase II and the proteasomes
    import large_test as LT
    net = json.load(open(os.path.join(HERE, "large_networks.json"))); res["large"] = {}
    for pdb, d in net.items():
        ch, rep, tests, sub = LT.setup(pdb, d)
        for col, tol in (("atom_pairs", 0.0), ("buried_surface", 0.02)):
            E = [(e["a"], e["b"], e[col]) for e in d["interfaces"]]
            for how in HOW:
                ts, _ = best_histories(ch, transform(quant(E, tol), how), beam=BEAM, modules=modules_of(ch, E)); mods = modules_of(ch, E)
                r = dict(trees=len(ts), recovered=sum(LT.recovered(t, rep) for t in ts) / len(ts), **{k: sum(LT.order3(t, v) for t in ts) / len(ts) for k, v in tests.items()}); res["large"][f"{pdb}, {col}, {how}"] = r
                out(f"{pdb} complete ({len(ch)} chains), {col:15s} module clocks, {how:13s}: recovered {r['recovered']:.2f}/{len(rep)}  " + "  ".join(f"{k}: {r[k]:.3f}" for k in tests))
                for sname, (sc, srep, stests) in sub.items():
                    if len(sc) == len(ch): continue
                    Es = [e for e in E if e[0] in sc and e[1] in sc]; ts, _ = best_histories(sc, transform(quant(Es, tol), how), beam=BEAM, modules=modules_of(sc, Es)); out('      modules of the half: ' + ' | '.join(''.join(m) for m in modules_of(sc, Es)))
                    r = dict(trees=len(ts), recovered=sum(LT.recovered(t, srep) for t in ts) / len(ts), **{k: sum(LT.order3(t, v) for t in ts) / len(ts) for k, v in stests.items()}); res["large"][f"{pdb}, {sname}, {col}, {how}"] = r
                    out(f"{pdb} {sname} ({len(sc)} chains), {col:15s} module clocks, {how:13s}: recovered {r['recovered']:.2f}/{len(srep)}  " + "  ".join(f"{k}: {r[k]:.3f}" for k in stests))
    # --- complex I
    J = os.path.join(HERE, "..", "joinflow"); d = json.load(open(os.path.join(J, "c1_contacts.json")))["7ARD"]; name = d["chains"]; chains = sorted(name); Ifs = d["interfaces"]; BS = json.load(open(os.path.join(J, "results", "bsa_7ARD.json")))["buried_surface"]
    ix = lambda Ls: [c for c in chains if name[c] in Ls]; Ncore = ix(["24 kDa", "51 kDa", "75 kDa", "B8"]); Qcore = ix(["ND7", "ND9", "PSST", "TYKY"]); P = ix(["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"]); V = ix(["24 kDa", "51 kDa", "75 kDa"])
    def describe(tree):
        cl = [frozenset(x) for x in B.clusters_of(tree)] + [frozenset(chains)]; lca = lambda a, b: min(len(x) for x in cl if a in x and b in x); t = dict(QP_then_N=0, NQ_then_P=0, NP_then_Q=0); n = 0
        for a, q, p in itertools.product(Ncore, Qcore, P):
            x, y, z = lca(q, p), lca(a, q), lca(a, p); mn = min(x, y, z); t["QP_then_N" if x == mn else "NQ_then_P" if y == mn else "NP_then_Q"] += 1; n += 1
        return dict(order_of_three={k: v / n for k, v in t.items()}, N_core=frozenset(Ncore) in cl, Q_core=frozenset(Qcore) in cl, V1_V2_S1=frozenset(V) in cl)
    res["complex I"] = {}
    for label, E, tol in (("atom pairs", [(e["a"], e["b"], e["atom_pairs"]) for e in Ifs], 0.0), ("buried surface", [(e["a"], e["b"], BS[e["a"] + "+" + e["b"]]) for e in Ifs], 0.02)):
        for how in HOW:
            mods = modules_of(chains, E); ts, _ = best_histories(chains, transform(quant(E, tol), how), beam=BEAM, modules=mods); out('      modules: ' + ' | '.join(','.join(name[c] for c in m) for m in mods)); ds = [describe(t) for t in ts]; r = dict(trees=len(ts), order_of_three={k: sum(x["order_of_three"][k] for x in ds) / len(ds) for k in ds[0]["order_of_three"]}, **{k: sum(x[k] for x in ds) / len(ds) for k in ("N_core", "Q_core", "V1_V2_S1")})
            res["complex I"][f"{label}, {how}"] = r; out(f"complex I (51 chains), {label:15s} module clocks, {how:13s}: {json.dumps(r)}")
    json.dump(res, open(os.path.join(HERE, "module_clocks.json"), "w"), indent=1); open(os.path.join(HERE, "module_clocks.txt"), "w").write("\n".join(L) + "\n")
