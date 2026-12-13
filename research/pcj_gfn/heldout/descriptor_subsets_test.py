"""How many of the five descriptors does the weighted score need?

weighted_benchmark21_test.py scores the 21 complexes of Peterson et al. with the logarithm of the buried
surface and five descriptors, the importance of each taken from the other 24 complexes so that no complex
contributes to its own score. This script runs that same protocol for every subset of the five, so that the
score can be read against the number of descriptors it uses.

Two readings are reported, and they answer different questions.

  Every subset. The table of all 32 subsets. Reading the best line of that table as a result would be
  choosing the descriptors on the benchmark the result is measured on, so the table says what is reachable,
  not what would transfer.

  Chosen inside the fold. For each held-out complex, the subset is chosen on the other complexes alone and
  then applied to the held-out one. No complex contributes to the choice of descriptors used to score it,
  so this is the number to quote.

    python3 descriptor_subsets_test.py [--method "PCJ with time"]

Writes descriptor_subsets_test.json and .txt.
"""
import argparse, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importance_weighted_test as W, composition_test as CT

bsa = json.load(open(os.path.join(HERE, "bsa_tables.json")))
ALL = list(W.cases)
PET = [p for p in ALL if p in bsa]                      # the 21 complexes of Peterson et al.
FIVE = tuple(W.DESC)

mean = lambda m, ch, E, sc: (lambda ts: sum(sc(t) for t in ts) / len(ts))(CT.trees(m, ch, E))


def recovered(p, subset, train, method):
    """The reported subcomplexes complex p recovers, scored with importances learned from `train`."""
    keep = W.DESC
    try:
        W.DESC = tuple(subset)
        line, imp = W.learn(train)
        c = W.cases[p]
        return mean(method, c["ch"], W.scored(c["I"], line, imp), c["score"])
    finally:
        W.DESC = keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="PCJ with time", choices=list(CT.METHODS))
    a = ap.parse_args()
    L = []
    out = lambda t: (L.append(t), print(t, flush=True))[0]

    subsets = [s for k in range(len(FIVE) + 1) for s in itertools.combinations(FIVE, k)]
    total = sum(W.cases[p]["n"] for p in PET)
    out("%d complexes of Peterson et al., %d reported subcomplexes; method: %s"
        % (len(PET), total, a.method))
    out("the importance of each descriptor is taken from the other 24 complexes, as in the manuscript\n")

    # ---- every subset
    table = {}
    for sub in subsets:
        table[sub] = sum(recovered(p, sub, [q for q in ALL if q != p], a.method) for p in PET)
    out("every subset, best first within each size")
    best_by_size = {}
    for k in range(len(FIVE) + 1):
        rows = sorted(((table[s], s) for s in subsets if len(s) == k), reverse=True)
        best_by_size[k] = rows[0]
        for v, s in rows:
            out("  %d  %6.2f  %s" % (k, v, ", ".join(s) if s else "size alone"))
    out("")

    # ---- the subset chosen inside each fold
    picked, got = {}, 0.0
    for p in PET:
        train = [q for q in ALL if q != p]
        # score every other complex of the benchmark with importances that also leave that complex out
        scores = {}
        for sub in subsets:
            scores[sub] = sum(recovered(q, sub, [r for r in ALL if r not in (p, q)], a.method)
                              for q in PET if q != p)
        best = max(sorted(subsets, key=len), key=lambda s: scores[s])   # ties go to the smaller subset
        picked[p] = best
        got += recovered(p, best, train, a.method)
    sizes = [len(picked[p]) for p in PET]
    out("chosen inside the fold: %.2f of %d" % (got, total))
    out("  subset size used: median %d, range %d to %d" % (sorted(sizes)[len(sizes) // 2], min(sizes), max(sizes)))
    for p in PET:
        out("    %-6s %s" % (p, ", ".join(picked[p]) if picked[p] else "size alone"))

    out("\nfor comparison, all five descriptors: %.2f; size alone: %.2f"
        % (table[FIVE], table[()]))

    json.dump({"method": a.method, "complexes": PET, "reported": total,
               "every_subset": {"|".join(s): v for s, v in table.items()},
               "best_by_size": {k: {"subset": list(s), "recovered": v} for k, (v, s) in best_by_size.items()},
               "chosen_in_fold": {"recovered": got, "subsets": {p: list(picked[p]) for p in PET}},
               "all_five": table[FIVE], "size_alone": table[()]},
              open(os.path.join(HERE, "descriptor_subsets_test.json"), "w"), indent=1)
    open(os.path.join(HERE, "descriptor_subsets_test.txt"), "w").write("\n".join(L) + "\n")
