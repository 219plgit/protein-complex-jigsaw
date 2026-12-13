"""What does the learned sampler add over a rule that already reads the interfaces?

The exact probability of a split of a subcomplex is proportional to exp(w + log Z(a) + log Z(b)): a local
term w from the interfaces broken by the split, and the partition functions of the two parts, which count
how each part can still be built.  A rule that reads the structure can have the local term for nothing.  It
cannot have the partition functions, which are the expensive part.  These baselines therefore separate the
structural information from the combinatorics:

  uniform             every legal split equally likely (the floor already in the manuscript)
  interface rule      proportional to exp(w), the exact local term, with no partition functions
  buried area         proportional to exp of the summed crossing score, the plainer reading of the same areas
  largest interface   all the mass on the split whose local term is largest, a deterministic rule

Each is evaluated on the complexes of the transfer experiment, against the same exact split probabilities
and with the same metric: the mean total variation over the subcomplexes with more than one split.  The
sampler's own numbers are read from transfer_distance.json, so nothing is retrained here.

    python3 interface_baselines.py [--json transfer_distance.json]
"""
import argparse, json, math, os, sys
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "heldout"))
from transfer_wl import complex_problems
from common_v2 import evaluate


class Uniform(nn.Module):
    def forward(self, P, m, a, b):
        return torch.zeros(len(a))


class InterfaceRule(nn.Module):
    """The exact local term of the split, without the partition functions of the two parts."""
    def forward(self, P, m, a, b):
        return torch.from_numpy(np.asarray(P.states[m][2], dtype=np.float32))


class BuriedArea(nn.Module):
    """The summed score of the interfaces the split breaks, read straight off the network."""
    def forward(self, P, m, a, b):
        A, B = P.bits[a], P.bits[b]
        return torch.einsum("si,ij,sj->s", A, P.tadj * P.tW, B)


class Largest(nn.Module):
    """All the mass on the split with the largest local term."""
    def forward(self, P, m, a, b):
        w = np.asarray(P.states[m][2], dtype=np.float64)
        out = np.full(len(w), -30.0)
        out[int(np.argmax(w))] = 30.0
        return torch.from_numpy(out.astype(np.float32))


class Balanced(nn.Module):
    """A rule that reads no interface at all: the more even the split, the more likely."""
    def forward(self, P, m, a, b):
        A, B = P.bits[a].sum(1), P.bits[b].sum(1)
        return torch.log(torch.minimum(A, B))


class Exact(nn.Module):
    """The local term and both partition functions: the exact policy, as a check on this harness."""
    def forward(self, P, m, a, b):
        z = np.array([P.logZ[int(x)] + P.logZ[int(y)] for x, y in zip(a.tolist(), b.tolist())], dtype=np.float32)
        return torch.from_numpy(np.asarray(P.states[m][2], dtype=np.float32) + z)


RULES = [("uniform", Uniform), ("interface rule", InterfaceRule), ("buried area", BuriedArea),
         ("balanced split", Balanced), ("largest interface", Largest), ("exact (check)", Exact)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="transfer_distance.json")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    D = json.load(open(a.json))
    C = D["complexes"]
    pool = D.get("pool_subunits", [])
    lo, hi = (min(pool), max(pool)) if pool else (6, 14)
    PR = complex_problems()
    names = sorted(k for k in PR if k in C)

    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]
    out("%d complexes, the same exact split probabilities and the same metric as the transfer experiment"
        % len(names))
    out("the sampler's numbers are read from %s and nothing is retrained" % os.path.basename(a.json))

    rows = {}
    for k in names:
        P = PR[k]
        r = {"chains": P.n_chains, "states": len(P.choice), "sampler": C[k]["mean_tv"]}
        for label, cls in RULES:
            r[label] = float(evaluate(cls(), P)["mean_tv"])
        rows[k] = r

    out("\n%-8s %7s %8s %10s %10s %10s %10s"
        % ("complex", "chains", "states", "sampler", "uniform", "interface", "largest"))
    for k in names:
        r = rows[k]
        out("%-8s %7d %8d %10.4f %10.4f %10.4f %10.4f"
            % (k, r["chains"], r["states"], r["sampler"], r["uniform"], r["interface rule"],
               r["largest interface"]))

    def summarise(keys, title):
        out("\n%s (%d complexes)" % (title, len(keys)))
        for label in ["sampler"] + [n for n, _ in RULES]:
            v = [rows[k][label] for k in keys]
            out("  %-18s mean %.4f   median %.4f   worst %.4f"
                % (label, float(np.mean(v)), float(np.median(v)), float(np.max(v))))
        for label in [n for n, _ in RULES]:
            better = sum(1 for k in keys if rows[k]["sampler"] < rows[k][label])
            tie = sum(1 for k in keys if abs(rows[k]["sampler"] - rows[k][label]) < 1e-12)
            ratio = float(np.mean([rows[k][label] for k in keys]) / np.mean([rows[k]["sampler"] for k in keys]))
            out("  the sampler is better than %-18s in %2d of %2d (%d tied); %.1f times lower on average"
                % (label, better, len(keys), tie, ratio))

    worst_exact = max(rows[k]["exact (check)"] for k in names)
    out("\ncheck: the exact policy reaches %.2e on the worst complex, so the comparison is sound"
        % worst_exact)
    assert worst_exact < 1e-5, "the harness does not reproduce the exact probabilities"

    summarise(names, "all complexes")
    inr = [k for k in names if lo <= rows[k]["chains"] <= hi]
    summarise(inr, "inside the size range of the training pool (%d to %d subunits)" % (lo, hi))

    json.dump({"complexes": rows, "rules": [n for n, _ in RULES], "in_range": inr},
              open(os.path.join(a.outdir, "interface_baselines.json"), "w"), indent=1)
    open(os.path.join(a.outdir, "interface_baselines.txt"), "w").write("\n".join(L) + "\n")
