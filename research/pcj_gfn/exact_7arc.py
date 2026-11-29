"""Exact PCJ calculation on the 16-chain 7ARC interface network (interfaces only, modular assembly).
Reads the released contact list; reproduces the weights of research/analyse_7arc_hgt.py."""
import csv, math, sys, time, json
import numpy as np
CSV = sys.argv[1]
rows = list(csv.DictReader(open(CSV)))
chains = sorted({r["chain_a"] for r in rows} | {r["chain_b"] for r in rows})
name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
n = len(chains); idx = {c: i for i, c in enumerate(chains)}
vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); st = max(vals.std(), 1.0)
adj = np.zeros((n, n), dtype=np.float32); W = np.zeros((n, n), dtype=np.float32)
for r in rows:
    i, j = idx[r["chain_a"]], idx[r["chain_b"]]
    adj[i, j] = adj[j, i] = 1
    W[i, j] = W[j, i] = float(np.clip((math.log1p(int(r["atom_pairs"])) - mean) / st, -1.5, 1.5))
print("chains", n, "interfaces", len(rows), "loops", len(rows) - n + 1)
N = 1 << n; nb = [sum(1 << j for j in range(n) if adj[i, j]) for i in range(n)]
t0 = time.time()
# connected subsets
conn = bytearray(N)
for m in range(1, N):
    found = m & -m; todo = found
    while todo:
        q = todo & -todo; todo -= q
        nx = nb[q.bit_length() - 1] & m & ~found
        found |= nx; todo |= nx
    conn[m] = found == m
nconn = sum(conn); t1 = time.time()
# number and total weight of interfaces inside each subset (for crossing sums)
EC = np.zeros(N, dtype=np.int32); EW = np.zeros(N, dtype=np.float64)
for m in range(1, N):
    low = m & -m; i = low.bit_length() - 1; rest = m ^ low
    x = nb[i] & rest; c = 0; w = 0.0
    while x:
        q = x & -x; x -= q; c += 1; w += W[i, q.bit_length() - 1]
    EC[m] = EC[rest] + c; EW[m] = EW[rest] + w
EC = EC.tolist(); EW = EW.tolist()
order = sorted((m for m in range(1, N) if conn[m]), key=lambda m: bin(m).count("1"))
count = {}; logZ = {}; ent = {}       # trees (equal weights); weighted log partition; entropy (nats) of weighted tree distribution
nsplit = {}; maxsplit = 0
for m in order:
    if m & (m - 1) == 0:
        count[m] = 1; logZ[m] = 0.0; ent[m] = 0.0; continue
    anchor = m & -m; rest = m ^ anchor; sub = rest; tot = 0; terms = []; k = 0
    while True:                       # all submasks 'sub' of rest; a = sub|anchor would include full mask when sub==rest
        a = sub | anchor; b = m ^ a
        if b and conn[a] and conn[b]:
            k += 1; tot += count[a] * count[b]
            c = EC[m] - EC[a] - EC[b]; w = EW[m] - EW[a] - EW[b]
            terms.append((logZ[a] + logZ[b] + (w / c) * math.log1p(c), a, b))
        if sub == 0: break
        sub = (sub - 1) & rest
    count[m] = tot; nsplit[m] = k; maxsplit = max(maxsplit, k)
    mx = max(t[0] for t in terms); z = mx + math.log(sum(math.exp(t[0] - mx) for t in terms)); logZ[m] = z
    h = 0.0
    for l, a, b in terms:
        p = math.exp(l - z)
        if p > 0: h += p * (-math.log(p) + ent[a] + ent[b])
    ent[m] = h
t2 = time.time(); full = N - 1
res = dict(chains=n, interfaces=len(rows), connected_subcomplexes=int(nconn), assembly_trees=count[full],
           splits_at_full_complex=nsplit[full], max_splits_at_any_state=maxsplit,
           states_with_a_choice=sum(1 for m, k in nsplit.items() if k > 1),
           Neff_weighted=math.exp(ent[full]), log10_trees=math.log10(count[full]),
           seconds_connectivity=round(t1 - t0, 2), seconds_flow=round(t2 - t1, 2), seconds_total=round(t2 - t0, 2))
print(json.dumps(res, indent=1))
import pickle
pickle.dump(dict(chains=chains, name=name, adj=adj, W=W, count=count, logZ=logZ, nsplit=nsplit, conn=bytes(conn), EC=EC, EW=EW), open("exact_7arc.pkl", "wb"))
