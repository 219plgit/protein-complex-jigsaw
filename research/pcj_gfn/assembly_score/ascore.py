"""Assembly support as a score for candidate interface networks (equal weights, modular assembly).
score(model) = mean over the subcomplexes observed in experiments of their exact support under the model (0 when the model forbids one)."""
import sys, math, itertools, random, json, time
def passes(n, edges, needs=()):
    """exact number of assembly trees Z(m) of every connected subset, and the support of every subset (top-down)"""
    N = 1 << n; nb = [0] * n
    for i, j in edges: nb[i] |= 1 << j; nb[j] |= 1 << i
    conn = bytearray(N)
    for m in range(1, N):
        found = m & -m; todo = found
        while todo:
            q = todo & -todo; todo -= q; nx = nb[q.bit_length() - 1] & m & ~found; found |= nx; todo |= nx
        conn[m] = found == m and (m & (m - 1) == 0 or all(not (m >> q & 1) or (m >> p & 1) for p, q in needs))
    if not conn[N - 1]: return None
    order = sorted((m for m in range(1, N) if conn[m]), key=lambda m: bin(m).count("1"))
    Z = {}; splits = {}
    for m in order:
        if m & (m - 1) == 0: Z[m] = 1; continue
        anchor = m & -m; rest = m ^ anchor; sub = rest; z = 0; sp = []
        while True:
            a = sub | anchor; b = m ^ a
            if b and conn[a] and conn[b]: w = Z[a] * Z[b]; z += w; sp.append((a, b, w))
            if sub == 0: break
            sub = (sub - 1) & rest
        Z[m] = z; splits[m] = sp
    r = {N - 1: 1.0}
    for m in reversed(order):
        rm = r.get(m, 0.0)
        if rm == 0.0 or m & (m - 1) == 0: continue
        z = Z[m]
        for a, b, w in splits[m]:
            p = rm * (w / z)
            if a & (a - 1): r[a] = r.get(a, 0.0) + p
            if b & (b - 1): r[b] = r.get(b, 0.0) + p
    return Z[N - 1], r
def score(n, edges, observed, needs=()):
    out = passes(n, edges, needs)
    if out is None: return None
    z, r = out; s = [r.get(m, 0.0) for m in observed]
    bysize = {}
    for m, v in r.items():
        if m & (m - 1): bysize.setdefault(bin(m).count("1"), []).append(v)
    # percentile of each observed subcomplex among the connected subcomplexes of the same size in this model (0 when forbidden)
    pc = [sum(x <= v + 1e-15 for x in bysize[bin(m).count("1")]) / len(bysize[bin(m).count("1")]) if v > 0 else 0.0 for m, v in zip(observed, s)]
    return dict(trees=z, supports=s, allowed=sum(x > 0 for x in s), score=sum(s) / len(s), rank_score=sum(pc) / len(pc))
