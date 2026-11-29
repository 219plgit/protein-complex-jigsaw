"""How the exact modular calculation scales: random connected networks with the mean degree of 7ARC (5.75)."""
import random, time, sys, json
def run(n, deg, seed):
    rng = random.Random(seed); edges = set()
    order = list(range(n)); rng.shuffle(order)
    for a, b in zip(order[:-1], order[1:]): edges.add((min(a, b), max(a, b)))
    target = round(n * deg / 2)
    while len(edges) < target:
        a, b = rng.sample(range(n), 2); edges.add((min(a, b), max(a, b)))
    nb = [0] * n
    for a, b in edges: nb[a] |= 1 << b; nb[b] |= 1 << a
    N = 1 << n; t0 = time.time(); conn = bytearray(N)
    for m in range(1, N):
        found = m & -m; todo = found
        while todo:
            q = todo & -todo; todo -= q
            nx = nb[q.bit_length() - 1] & m & ~found
            found |= nx; todo |= nx
        conn[m] = found == m
    order = sorted((m for m in range(1, N) if conn[m]), key=lambda m: bin(m).count("1"))
    count = {}; steps = 0
    for m in order:
        if m & (m - 1) == 0: count[m] = 1; continue
        anchor = m & -m; rest = m ^ anchor; sub = rest; tot = 0
        while True:
            a = sub | anchor; b = m ^ a
            if b and conn[a] and conn[b]: tot += count[a] * count[b]; steps += 1
            if sub == 0: break
            sub = (sub - 1) & rest
        count[m] = tot
    return dict(n=n, interfaces=len(edges), connected_subcomplexes=len(order), splits=steps, trees=float(count[N - 1]), seconds=round(time.time() - t0, 2))
for n in [int(x) for x in sys.argv[1:]]:
    print(json.dumps(run(n, 5.75, 7)), flush=True)
