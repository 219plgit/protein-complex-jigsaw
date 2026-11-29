"""Does adding one structural fact, that the peripheral arm is built on the membrane arm, give the known order of assembly?
The membrane arm is added to the 7ARC interface network as a nucleus in contact with the chains that dock on it in the complete complex (7ARD).
Nucleated assembly, exact: every chain binds to something already in place. For each chain: its mean position in the allowed binding orders."""
import sys, os, csv, math, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = next(f for f in (os.path.join(HERE, "7arc_contacts_annotated.csv"), os.path.join(HERE, "..", "incomplete", "7arc_contacts_annotated.csv")) if os.path.exists(f))
rows = list(csv.DictReader(open(CSV))); name = {}
for r in rows: name[r["chain_a"]] = r["protein_a"]; name[r["chain_b"]] = r["protein_b"]
chains = sorted(name); P = [name[c] for c in chains]; idx = {p: i for i, p in enumerate(P)}; n = len(P)
vals = np.array([math.log1p(int(r["atom_pairs"])) for r in rows]); mean = vals.mean(); sd = max(vals.std(), 1.0)
nb = [0] * n; W = np.zeros((n, n))
for r in rows:
    i, j = idx[r["protein_a"]], idx[r["protein_b"]]; nb[i] |= 1 << j; nb[j] |= 1 << i; W[i, j] = W[j, i] = float(np.clip((math.log1p(int(r["atom_pairs"])) - mean) / sd, -1.5, 1.5))
Q = ["ND7", "ND9", "PSST", "TYKY", "B13"]; N = ["51 kDa", "24 kDa", "75 kDa", "B8"]; LATE = ["18 kDa", "13 kDa", "B17.2", "B14", "B14.5a", "SDAP2"]
def run(dock, weighted):
    d = sum(1 << idx[x] for x in dock); full = (1 << n) - 1
    def allowed(S): return [v for v in range(n) if not S >> v & 1 and ((d >> v & 1) or (nb[v] & S))]
    def w(S, v):
        if not weighted: return 1.0
        c = [W[v, u] for u in range(n) if S >> u & 1 and nb[v] >> u & 1]            # same join weight as elsewhere: mean score times log(1 + number of interfaces)
        return math.exp(np.mean(c) * math.log1p(len(c))) if c else 1.0
    F = {full: 1.0}; order = sorted(range(full + 1), key=lambda S: -bin(S).count("1"))
    for S in order:
        if S == full: continue
        F[S] = sum(w(S, v) * F[S | 1 << v] for v in allowed(S))
    vis = {0: 1.0}; pos = np.zeros((n, n))
    for S in sorted(range(full + 1), key=lambda S: bin(S).count("1")):
        p = vis.get(S, 0.0)
        if p == 0 or S == full or F[S] == 0: continue
        k = bin(S).count("1")
        for v in allowed(S):
            q = p * w(S, v) * F[S | 1 << v] / F[S]; pos[v, k] += q; vis[S | 1 << v] = vis.get(S | 1 << v, 0.0) + q
    mp = pos @ np.arange(1, n + 1)
    # probability that the whole Q module is in place before the first chain of the N module core
    qm = sum(1 << idx[x] for x in Q); nm = sum(1 << idx[x] for x in N)
    pq = sum(p for S, p in vis.items() if S & qm == qm and S & nm == 0 and all(not ((S | 1 << v) & nm == 0) or True for v in [0]) and False) if False else None
    return F[0], mp, vis
out = {}
# docking chains measured on the complete complex (7ARD; c1/docking.json): the three on ND1/ND3, and all seven with any contact to the membrane arm or the bridge domains
for dock in (["PSST", "ND7", "TYKY"], ["PSST", "ND7", "TYKY", "B14", "SDAP2", "ND9", "B13"]):
    for weighted in (False, True):
        Z, mp, vis = run(dock, weighted); key = "+".join(dock) + (" | size-derived weights" if weighted else " | equal weights")
        g = lambda L: float(np.mean([mp[idx[x]] for x in L]))
        qm = sum(1 << idx[x] for x in Q); nm = sum(1 << idx[x] for x in N)
        # probability that the Q module is complete before any chain of the N core is placed: states with Q complete and N core empty are 'gates' (each order passes at most one first such state)
        first = 0.0
        for S, p in vis.items():
            if S & qm == qm and S & nm == 0:
                # count only the first time Q becomes complete: the previous state lacked one Q chain
                pass
        out[key] = dict(orders=Z if not weighted else None, mean_position={P[i]: float(mp[i]) for i in range(n)}, Q=g(Q), N=g(N), late=g(LATE))
        rank = sorted(range(n), key=lambda i: mp[i])
        print(f"== nucleus docks on {key}" + (f" | {Z:.3g} binding orders" if not weighted else ""))
        print(f"   mean position (1 first, 16 last): Q module {g(Q):.1f}   N module core {g(N):.1f}   late accessory subunits {g(LATE):.1f}   39 kDa {mp[idx['39 kDa']]:.1f}")
        print("   order by mean position: " + "  ".join(f"{P[i]} {mp[i]:.1f}" for i in rank))
json.dump(out, open(os.path.join(HERE, "nucleated_7arc.json"), "w"), indent=1)
