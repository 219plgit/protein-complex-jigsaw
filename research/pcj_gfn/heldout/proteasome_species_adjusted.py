"""Does the distance between two proteasomes follow sequence divergence, or only their difference in size?

The eleven structures of proteasome_species_test.py all have 28 chains, so the number of chains cannot
confound that comparison and there is nothing to hold fixed there. What does vary is the number of
interfaces, from 70 to 80. Two structures that differ in interface count could be further apart in
Weisfeiler-Lehman distance for that reason alone, so this script holds that difference fixed and asks
whether the relation with sequence divergence survives.

The permutation relabels the species, as proteasome_species_test.py does, rather than permuting the pairs:
the 55 pairs are not independent, since each species appears in ten of them.

    python3 proteasome_species_adjusted.py [--permutations 20000]

Reads proteasome_species.json and proteasome_species_test.json; writes proteasome_species_adjusted.json
and .txt.
"""
import argparse, itertools, json, math, os, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rank(v):
    """Ranks of ``v``, with tied values sharing the average of their ranks."""
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    out = np.empty(len(v), float)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


def spearman(x, y):
    a, b = rank(x), rank(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def partial(x, y, z):
    xy, xz, yz = spearman(x, y), spearman(x, z), spearman(y, z)
    return (xy - xz * yz) / math.sqrt((1 - xz ** 2) * (1 - yz ** 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    D = json.load(open(os.path.join(HERE, "proteasome_species.json")))
    R = json.load(open(os.path.join(HERE, "proteasome_species_test.json")))
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]

    chains = sorted({len(v["chains"]) for v in D.values()})
    ifaces = {k: len(v["interfaces"]) for k, v in D.items()}
    out("%d structures; chains %s; interfaces %d to %d"
        % (len(D), chains, min(ifaces.values()), max(ifaces.values())))
    out("every structure has the same number of chains, so chain count cannot confound this comparison")

    P = sorted(D)
    pairs = R["pairs"]
    dm, vm = {}, {}
    for k, r in pairs.items():
        x, y = k.split("|")
        dm[(x, y)] = dm[(y, x)] = r["distance"]
        vm[(x, y)] = vm[(y, x)] = r["sequence_divergence"]
    cmb = list(itertools.combinations(P, 2))
    gap = [abs(ifaces[x] - ifaces[y]) for x, y in cmb]

    def vectors(perm):
        m = dict(zip(P, perm))
        return ([dm[(x, y)] for x, y in cmb], [vm[(m[x], m[y])] for x, y in cmb])

    d0, v0 = vectors(P)
    out("\n%d pairs" % len(cmb))
    out("  the difference in interface count against the distance   %+.3f" % spearman(d0, gap))
    out("  the difference in interface count against the divergence %+.3f" % spearman(v0, gap))

    obs_raw, obs_adj = spearman(d0, v0), partial(d0, v0, gap)
    rng = random.Random(a.seed)
    ge_r = ge_a = 0
    for _ in range(a.permutations):
        d, v = vectors(rng.sample(P, len(P)))
        ge_r += abs(spearman(d, v)) >= abs(obs_raw) - 1e-12
        ge_a += abs(partial(d, v, gap)) >= abs(obs_adj) - 1e-12
    p_raw = (ge_r + 1) / (a.permutations + 1)
    p_adj = (ge_a + 1) / (a.permutations + 1)
    out("\nthe species relabelled, %d permutations" % a.permutations)
    out("  distance against sequence divergence                        %+.3f (p=%.4f)" % (obs_raw, p_raw))
    out("  the same with the difference in interface count held fixed  %+.3f (p=%.4f)" % (obs_adj, p_adj))

    json.dump(dict(structures=len(D), chains=chains, pairs=len(cmb),
                   interfaces=[min(ifaces.values()), max(ifaces.values())],
                   gap_vs_distance=spearman(d0, gap), gap_vs_divergence=spearman(v0, gap),
                   raw=dict(rho=obs_raw, p=p_raw), adjusted=dict(rho=obs_adj, p=p_adj)),
              open(os.path.join(HERE, "proteasome_species_adjusted.json"), "w"), indent=1)
    open(os.path.join(HERE, "proteasome_species_adjusted.txt"), "w").write("\n".join(L) + "\n")
