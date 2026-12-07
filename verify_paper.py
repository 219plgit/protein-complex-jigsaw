"""
verify_paper.py -- check every numerical claim in the manuscript against live
computation.

One command reproduces, from the declared encodings, each figure that appears in
the text, and reports PASS or FAIL per claim with the expected and obtained
values. Intended as the release gate and as the reproducibility entry point for
a reader: nothing here is hard-coded except the CLAIMS themselves, which are
transcribed from the manuscript.

    python3 verify_paper.py            # full suite
    python3 verify_paper.py --section eif3

Requires sj_prob.py, sj_navigate.py, sj_cryoem.py in the same directory.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from typing import Callable, Dict, List, Tuple

from sj_prob import (TypedModel, seeded_F, merger_F, merger_support,
                     drop_relations, decision_value_relation)
from sj_navigate import Navigator
from sj_cryoem import CryoEMAnalysis, Observation

RESULTS: List[Tuple[str, str, object, object, bool]] = []


def check(section: str, claim: str, expected, got, tol: float = 1e-9) -> None:
    if isinstance(expected, float) or isinstance(got, float):
        ok = abs(float(got) - float(expected)) <= max(tol, 5e-4)
    else:
        ok = expected == got
    RESULTS.append((section, claim, expected, got, ok))


# ---------------------------------------------------------------- encodings
V_EIF3 = ("Tif32", "Prt1", "Nip1", "Tif35", "Tif34")
C_DECL = frozenset(frozenset(e) for e in [
    ("Prt1", "Tif34"), ("Tif32", "Prt1"), ("Tif35", "Tif34"), ("Tif32", "Nip1")])
P_MERGER = (("Tif34", "Tif35"),)
P_SEEDED = (("Prt1", "Tif34"), ("Prt1", "Tif32"),
            ("Tif34", "Tif35"), ("Tif32", "Nip1"))
AF3 = {frozenset({"Tif32", "Prt1"}): (1.0, 195),
       frozenset({"Tif32", "Nip1"}): (1.0, 206),
       frozenset({"Tif35", "Tif34"}): (1.0, 84),
       frozenset({"Prt1", "Tif34"}): (1.0, 73),
       frozenset({"Prt1", "Tif35"}): (1.0, 70),
       frozenset({"Prt1", "Nip1"}): (1.0, 60),
       frozenset({"Tif32", "Tif35"}): (1.0, 40),
       frozenset({"Nip1", "Tif35"}): (0.8, 92),
       frozenset({"Nip1", "Tif34"}): (0.1, 24)}
AF10 = frozenset(e for e, (r, _) in AF3.items() if r >= 1.0)
AF8 = frozenset(e for e, (r, _) in AF3.items() if r >= 0.8)
Q_GI = frozenset({"Tif35", "Tif34"})
Q_BI = frozenset({"Prt1", "Tif34"})
Q_BGI = frozenset({"Prt1", "Tif35", "Tif34"})


# ------------------------------------------------- weighted-tree machinery
def enumerate_trees(model: TypedModel):
    def rec(S):
        S = frozenset(S)
        if len(S) == 1:
            return [(next(iter(S)), [])]
        if not model.valid_intermediate(S):
            return []
        out, anchor = [], min(S)
        for r in range(len(S)):
            for combo in itertools.combinations(sorted(S - {anchor}), r):
                A = frozenset({anchor}) | frozenset(combo)
                B = S - A
                if not B or not (model.valid_intermediate(A)
                                 and model.valid_intermediate(B)):
                    continue
                if not any(model.has_contact(u, v) for u in A for v in B):
                    continue
                for ta, ma in rec(A):
                    for tb, mb in rec(B):
                        out.append((tuple(sorted([repr(ta), repr(tb)])),
                                    ma + mb + [(A, B)]))
        return out
    return rec(frozenset(model.V))


def score(model, A, B, additive: bool) -> float:
    ks = [frozenset({u, v}) for u in A for v in B
          if frozenset({u, v}) in model.C and frozenset({u, v}) in AF3]
    if not ks:
        return 0.0
    if additive:
        return sum(AF3[e][0] + math.log(1 + AF3[e][1]) for e in ks)
    r = sum(AF3[e][0] for e in ks) / len(ks)
    return r + math.log(1 + sum(AF3[e][1] for e in ks))


def weighted(model, lam, additive=False):
    rows = [(f, m, lam * sum(score(model, A, B, additive) for A, B in m))
            for f, m in enumerate_trees(model)]
    mx = max(r[2] for r in rows)
    tot = sum(math.exp(r[2] - mx) for r in rows)
    return [(f, m, math.exp(w - mx) / tot) for f, m, w in rows]


def neff(rows) -> float:
    ps = [p for _, _, p in rows if p > 0]
    return 2 ** (-sum(p * math.log2(p) for p in ps))


def wsupport(rows, E) -> float:
    tot = 0.0
    for _, merges, p in rows:
        subs = {frozenset(A) for A, _ in merges} | {frozenset(B) for _, B in merges}
        if E in subs:
            tot += p
    return tot


# ------------------------------------------------------------- the sections
def sec_eif3() -> None:
    s = "eIF3 exact"
    seeded = TypedModel(V=V_EIF3, C=C_DECL, P=P_SEEDED)
    check(s, "seeded orders (of 24)", 6, seeded_F(seeded, "Prt1")(frozenset()))
    typed = TypedModel(V=V_EIF3, C=C_DECL, P=P_MERGER)
    check(s, "typed merger trees", 14, merger_F(typed)(frozenset(V_EIF3)))
    check(s, "contacts only, no temporal claim", 14,
          merger_F(TypedModel(V=V_EIF3, C=C_DECL, P=()))(frozenset(V_EIF3)))
    for lbl, E, exp in [("support g:i", Q_GI, 5), ("support b:i", Q_BI, 5),
                        ("support b:g:i", Q_BGI, 4)]:
        g, f = merger_support(typed, E)
        check(s, f"{lbl} (of 14)", exp, g)

    s = "eIF3 AlphaFold"
    for name, C, ntrees, gi in [("10/10", AF10, 27, 12), (">=8/10", AF8, 30, 15)]:
        m = TypedModel(V=V_EIF3, C=C, P=P_MERGER)
        check(s, f"AF3 {name} trees", ntrees, merger_F(m)(frozenset(V_EIF3)))
        g, f = merger_support(m, Q_GI)
        check(s, f"AF3 {name} g:i support", gi, g)


def sec_additivity() -> None:
    s = "additivity lemma"
    m = TypedModel(V=V_EIF3, C=AF10, P=P_MERGER)
    totals = {round(sum(score(m, A, B, True) for A, B in merges), 6)
              for _, merges in enumerate_trees(m)}
    check(s, "distinct edge-additive tree scores", 1, len(totals))
    check(s, "common total score", 38.4447, next(iter(totals)), tol=5e-4)
    check(s, "sum over all contacts equals it", round(next(iter(totals)), 4),
          round(sum(AF3[e][0] + math.log(1 + AF3[e][1]) for e in m.C), 4))
    for lam in (0.0, 1.0, 4.0):
        check(s, f"edge-additive N_eff at lambda={lam}", 27.0,
              neff(weighted(m, lam, additive=True)), tol=1e-6)

    s = "lambda sweep (interface-level)"
    for name, C, exp in [("declared", C_DECL, {0: 14.0, 1: 14.0, 2: 14.0, 4: 14.0}),
                         ("AF3 10/10", AF10, {0: 27.0, 1: 24.49, 2: 20.42, 4: 15.61}),
                         ("AF3 >=8/10", AF8, {0: 30.0, 1: 27.86, 2: 24.16, 4: 18.06})]:
        mm = TypedModel(V=V_EIF3, C=C, P=P_MERGER)
        for lam, e in exp.items():
            check(s, f"{name} N_eff at lambda={lam}", e,
                  round(neff(weighted(mm, lam)), 2), tol=0.02)

    s = "robustness band"
    lo, hi = 1.0, 0.0
    for C in (C_DECL, AF10, AF8):
        mm = TypedModel(V=V_EIF3, C=C, P=P_MERGER)
        for lam in (0, 0.25, 0.5, 1, 2, 4):
            v = wsupport(weighted(mm, lam), Q_GI)
            lo, hi = min(lo, v), max(hi, v)
    check("robustness band", "min support of Tif35-Tif34", 0.357, round(lo, 3), tol=0.002)
    check("robustness band", "max support of Tif35-Tif34", 0.500, round(hi, 3), tol=0.002)


def sec_deletion() -> None:
    s = "interface deletion"
    m = TypedModel(V=V_EIF3, C=AF10, P=P_MERGER)
    expect = {("Prt1", "Tif34"): 12, ("Tif35", "Tif34"): 15, ("Nip1", "Prt1"): 17,
              ("Prt1", "Tif32"): 20, ("Nip1", "Tif32"): 20,
              ("Tif32", "Tif35"): 23, ("Prt1", "Tif35"): 27}
    for pair, exp in expect.items():
        alt = TypedModel(V=V_EIF3, C=AF10 - {frozenset(pair)}, P=P_MERGER)
        check(s, f"delete {pair[0]}--{pair[1]}", exp,
              merger_F(alt)(frozenset(V_EIF3)))


def sec_attribution() -> None:
    s = "evidence attribution"
    seeded = TypedModel(V=V_EIF3, C=C_DECL, P=P_SEEDED)
    # Seed-anchored additions must contact the current complex (Proposition 1).
    # Under that rule the eIF3 contact graph alone fixes the 6 orders, so every
    # declared prerequisite is redundant (0 bits). The earlier 1-bit values came
    # from the prerequisite-only rule, which let Tif35 or Nip1 join a complex
    # they do not touch.
    check(s, "seeded orders, contacts only", 6,
          seeded_F(TypedModel(V=V_EIF3, C=C_DECL, P=()), "Prt1")(frozenset()))
    exp = {("Tif34", "Tif35"): 0.0, ("Tif32", "Nip1"): 0.0,
           ("Prt1", "Tif34"): 0.0, ("Prt1", "Tif32"): 0.0}
    for p, e in exp.items():
        r = decision_value_relation(seeded, "Prt1", drop_P=[p], label=str(p))
        check(s, f"delta H2 for {p[0]}->{p[1]} (bits)", e, round(r["bits_removed"], 3), tol=2e-3)
    r = decision_value_relation(seeded, "Prt1", drop_P=list(P_SEEDED), label="all")
    check(s, "all prerequisites jointly (bits)", 0.0, round(r["bits_removed"], 3), tol=2e-3)


def sec_cases() -> None:
    s = "case studies"
    V = ("mTOR", "mLST8", "RAPTOR", "S6K1", "FKBP12rap")
    C = frozenset(frozenset(e) for e in [("mTOR", "mLST8"), ("mTOR", "RAPTOR"),
                                         ("mTOR", "S6K1"), ("mTOR", "FKBP12rap")])
    X = frozenset({frozenset({"S6K1", "FKBP12rap"})})
    for state in [("mTOR", "mLST8", "RAPTOR", "S6K1"),
                  ("mTOR", "mLST8", "RAPTOR", "FKBP12rap")]:
        sub = TypedModel(V=state, C=frozenset(e for e in C if e <= frozenset(state)),
                         P=(), X=X)
        check(s, f"mTOR trees {state[-1]}", 6, merger_F(sub)(frozenset(state)))
    full = TypedModel(V=V, C=C, P=(), X=X)
    check(s, "joint FRB occupancy admissible", False,
          full.valid_intermediate(frozenset({"mTOR", "S6K1", "FKBP12rap"})))

    Vp = ("13S", "b1", "b5", "b6")
    Cp = frozenset(frozenset(e) for e in [("13S", "b1"), ("13S", "b5"), ("13S", "b6")])
    imposed = TypedModel(V=Vp, C=Cp, P=(("b5", "b6"), ("b6", "b1")))
    check(s, "proteasome under imposed order", 1,
          Navigator(imposed, "13S").n_histories())
    check(s, "proteasome with precedence removed", 6,
          Navigator(TypedModel(V=Vp, C=Cp, P=()), "13S").n_histories())


def sec_cryoem() -> None:
    s = "cryo-EM multimodality"
    V = ("13S", "b1", "b5", "b6")
    C = frozenset(frozenset({"13S", x}) for x in ("b1", "b5", "b6"))
    OBS = [Observation("13S+b1", frozenset({"13S", "b1"}), "9rla", 3.16),
           Observation("13S+b5+b6", frozenset({"13S", "b5", "b6"}), "9rm0", 3.29),
           Observation("13S+b1+b5", frozenset({"13S", "b1", "b5"}), "9rm1", 4.11),
           Observation("15S", frozenset({"13S", "b1", "b5", "b6"}), "9rlz", 3.12)]
    free = CryoEMAnalysis(TypedModel(V=V, C=C, P=()), "13S", OBS)
    cov = free.minimum_cover()
    check(s, "best single mechanism explains", 3, cov["best_single"])
    check(s, "minimum coexisting mechanisms", 2, cov["n_required"])
    check(s, "mutually exclusive observation pairs", 2, len(free.conflicts()))
    loo = {r["dropped"]: r["n_required"] for r in free.leave_one_out()}
    check(s, "conclusion carried by 9rm0 (drop -> 1)", 1, loo["13S+b5+b6"])
    check(s, "dropping 9rla still needs 2", 2, loo["13S+b1"])

    imposed = CryoEMAnalysis(
        TypedModel(V=V, C=C, P=(("b5", "b6"), ("b6", "b1"))), "13S", OBS)
    imp = [r for r in imposed.admissibility() if r["verdict"] == "IMPOSSIBLE"]
    check(s, "impossible under imposed order", 2, len(imp))


def sec_tool() -> None:
    """Bottlenecks, sensitivity to two sources of evidence, assembly score, symmetry, backward policies and orders of joins (Sections 3.3, 3.7, S7, S10.13, S12, S14)."""
    import json, os
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "src"))
    from pcjigsaw.analyse import read_model, analyse, sensitivity
    s = "tool"; ex = os.path.join(here, "examples", "analyse"); res = os.path.join(here, "research", "pcj_gfn")
    # eIF3 core, seven AlphaFold 3 interfaces, two sources of evidence
    m = read_model(os.path.join(ex, "eif3_af3_interactions.csv"), score_column="interface_residues", dependencies=[("Tif34", "Tif35")])
    check(s, "eIF3 AlphaFold network: assembly trees", 27, analyse(m)["modular"]["assembly_trees"])
    v = sensitivity(m, [("Prt1", "Tif35"), ("Prt1", "Nip1"), ("Tif32", "Tif35")], [["Tif34", "Tif35"], ["Prt1", "Tif34"]], steps=11)
    a, b = v["intermediates"]
    check(s, "support of Tif34-Tif35, interface size as score", 0.43, round(a["support_with_scores"], 2))
    check(s, "support of Prt1-Tif34", 0.30, round(b["support_with_scores"], 2))
    check(s, "order holds for computational scores up to (rho)", 1.0, max(h["rho"] for h in v["comparison"]["holds_up_to"] if h["largest_gamma"] is not None))
    check(s, "order holds for experimental scores up to (gamma), every rho", 0.6, min(h["largest_gamma"] for h in v["comparison"]["holds_up_to"]))
    check(s, "Tif34-Tif35 range, computational scores uncertain: low", 0.41, round(a["lower"][0][-1], 2))
    check(s, "Tif34-Tif35 range, computational scores uncertain: high", 0.46, round(a["upper"][0][-1], 2))
    check(s, "Tif34-Tif35 range, experimental scores uncertain: low", 0.30, round(a["lower"][-1][0], 2))
    check(s, "Tif34-Tif35 range, experimental scores uncertain: high", 0.60, round(a["upper"][-1][0], 2))
    # 7ARC bottlenecks (exact)
    m7 = read_model(os.path.join(here, "research", "results", "7arc_contacts_annotated.csv"), columns=("chain_a", "chain_b"), score_column="atom_pairs")
    bt = analyse(m7, bottlenecks=True)["bottlenecks"]
    check(s, "7ARC: interfaces needed by every pathway", 2, len(bt["indispensable_interfaces"]))
    check(s, "7ARC: obligatory intermediates", 0, len(bt["obligatory_intermediates"]))
    check(s, "7ARC: most shared intermediate, support", 0.137, round(bt["most_shared_intermediate"]["support_with_scores"], 3))
    check(s, "7ARC: a single subunit is added last", 0.83, round(bt["last_join"]["adds_one_subunit"], 2))
    # stored results of the long runs
    v7 = json.load(open(os.path.join(ex, "7arc_sensitivity.json")))["sensitivity"]
    check(s, "7ARC sensitivity: order of the two pairs holds up to gamma", 0.4, v7["comparison"]["holds_up_to"][0]["largest_gamma"])
    check(s, "7ARC sensitivity: exact calculations", 20091, v7["exact_calculations"])
    pol = {k: [json.load(open(os.path.join(res, "joinflow", "results_pb7ard", f"7ARD_pb_{k}_s{x}.json")))["result"] for x in (22, 23)] for k in ("orders", "learned")}
    lz = [r["logZ_importance"] for k in pol for r in pol[k]]; ess = [r["ess"] for k in pol for r in pol[k]]
    check(s, "7ARD: log Z of the two further policies, lowest", 146.50, round(min(lz), 2))
    check(s, "7ARD: log Z of the two further policies, highest", 146.53, round(max(lz), 2))
    check(s, "7ARD: effective sample size, lowest (%)", 50, round(100 * min(ess)))
    check(s, "7ARD: effective sample size, highest (%)", 56, round(100 * max(ess)))
    jo = json.load(open(os.path.join(res, "joinflow", "results", "join_orders.json")))
    check(s, "orders of joins per tree, 7ARC (two significant figures)", 160, round(sum(10 ** r["mean_log10_orders"] for r in jo["7ARC"]["runs"]) / 2, -1))
    check(s, "orders of joins per tree, 7ARD (millions)", 2, round(sum(10 ** r["mean_log10_orders"] for r in jo["7ARD"]["runs"]) / 2e6))
    bn = json.load(open(os.path.join(res, "joinflow", "results", "bottlenecks.json")))["7ARD"]
    check(s, "7ARD: interfaces needed by every pathway", 1, len(bn["bridge_interfaces"]))
    check(s, "7ARD: a single chain is added last", 0.93, round(sum(r["last_join_smaller_part"]["1"] for r in bn["runs"]) / 2, 2))
    # assembly support as a score for candidate models (Supplementary Section S14); the option --observed of pcjigsaw-analyse
    from pcjigsaw.analyse import assembly_score
    obs = [["Tif34", "Tif35"], ["Prt1", "Tif34"], ["Prt1", "Tif34", "Tif35"]]; dep = [("Tif34", "Tif35")]
    check(s, "assembly score of the eIF3 AlphaFold network", 0.93, round(assembly_score(read_model(os.path.join(ex, "eif3_af3_interactions.csv"), dependencies=dep), obs)["score"], 2))
    check(s, "assembly score of the eIF3 literature network", 1.0, assembly_score(read_model(os.path.join(ex, "eif3_interactions.csv"), dependencies=dep), obs)["score"])
    ad = os.path.join(res, "assembly_score"); net = json.load(open(os.path.join(ad, "eif3_networks.json")))
    check(s, "eIF3: connected interface networks of five subunits", 728, len(net))
    check(s, "eIF3: networks that allow the three observed subcomplexes", 224, sum(r["allowed"] == 3 for r in net))
    me = next(r for r in net if r["is_af3"]); same = [r for r in net if r["n_interfaces"] == 7]
    check(s, "eIF3: rank of the AlphaFold network among networks with seven interfaces", [18, 120], [1 + sum(r["rank_score"] > me["rank_score"] + 1e-12 for r in same), len(same)])
    mods = [["ND7", "ND9", "PSST", "TYKY", "B13"], ["ND7", "ND9", "PSST", "TYKY"], ["ND7", "ND9"], ["ND7", "ND9", "B13"], ["PSST", "TYKY"],
            ["51 kDa", "24 kDa", "75 kDa", "B8"], ["51 kDa", "24 kDa"], ["51 kDa", "24 kDa", "75 kDa"], ["75 kDa", "B8"], ["B14", "SDAP2"]]
    a7 = assembly_score(read_model(os.path.join(ad, "7arc_contacts_annotated.csv"), columns=("protein_a", "protein_b")), mods)
    check(s, "7ARC: assembly score of the native network", 0.80, round(a7["score"], 2))
    check(s, "7ARC: observed subcomplexes allowed by the native network", 10, a7["allowed"])
    dec = [r for q in (0, 1) for r in json.load(open(os.path.join(ad, f"decoys_7arc_{q}.json")))]; nat = next(r for r in dec if r["kind"] == "native")
    check(s, "7ARC: the tool reproduces the stored native score", True, abs(a7["score"] - nat["rank_score"]) < 1e-9)
    dec = [r for r in dec if r["kind"] != "native"]; check(s, "7ARC: candidate networks", 353, len(dec))

    def spearman(x, y):
        def ranks(v):
            o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
            while i < len(o):
                j = i
                while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
                for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
                i = j + 1
            return r
        a, b = ranks(x), ranks(y); ma, mb = sum(a) / len(a), sum(b) / len(b)
        return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    for kind, want in (("replaced", 0.91), ("removed", 0.70)):
        R = [r for r in dec if r["kind"] == kind]
        check(s, f"7ARC: Spearman of the score with the share of native interfaces, interfaces {kind}", want, round(spearman([r["native_kept"] / 46 for r in R], [r["rank_score"] for r in R]), 2))
    f1 = [2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"]) if r["native_kept"] else 0.0 for r in dec]
    check(s, "7ARC: Spearman of the score with the agreement of the interfaces (F1), all candidates", 0.87, round(spearman(f1, [r["rank_score"] for r in dec]), 2))
    far = [r for r in dec if r["kind"] == "replaced" and r["k"] >= 9]
    check(s, "7ARC: candidates with at most 80% native interfaces that score as high as the native network", [2, 161], [sum(r["rank_score"] >= nat["rank_score"] for r in far), len(far)])
    half = sorted(r["rank_score"] for r in dec if r["kind"] == "replaced" and r["k"] == 23)
    check(s, "7ARC: median score with half of the interfaces displaced", 0.23, round((half[11] + half[12]) / 2, 2))
    # pathways up to symmetry (Supplementary Section S7); the option --same of pcjigsaw-analyse
    from pcjigsaw.analyse import symmetry, Model
    hb = symmetry(read_model(os.path.join(ex, "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs"), [["A", "C"], ["B", "D"]])
    check(s, "haemoglobin: symmetries, assembly trees, trees up to symmetry", [2, 15, 9], [hb["symmetries"], hb["assembly_trees"], hb["trees_up_to_symmetry"]])
    by = {"+".join(r["subunits"]): r for r in hb["classes"]}
    check(s, "haemoglobin: any copy, equal weights (a1b1, a1b2, aa, bb)", [0.33, 0.33, 0.20, 0.20], [round(by[k]["support_any_copy"], 2) for k in ("A+B", "A+D", "A+C", "B+D")])
    check(s, "haemoglobin: any copy, with scores (a1b1, a1b2, aa, bb)", [0.40, 0.36, 0.13, 0.14], [round(by[k]["support_any_copy_with_scores"], 2) for k in ("A+B", "A+D", "A+C", "B+D")])
    check(s, "haemoglobin: one copy, with scores (a1b1, bb)", [0.25, 0.14], [round(by[k]["support_one_copy_with_scores"], 2) for k in ("A+B", "B+D")])
    sy = {r["label"]: r for r in json.load(open(os.path.join(res, "symmetry", "symmetry_examples.json")))["idealised networks"]}
    r7 = sy["ring of 7 identical subunits"]; check(s, "ring of seven: symmetries, trees, up to symmetry", [14, 462, 34], [r7["symmetries"], r7["assembly_trees"], r7["up_to_symmetry"]])
    d7 = sy["two stacked rings of 7 identical subunits"]; check(s, "two stacked rings of seven: trees, up to symmetry, reduction", [2220473864, 79304900, 28.0], [d7["assembly_trees"], d7["up_to_symmetry"], round(d7["reduction"], 2)])
    ab = sy["ring of seven alpha on a ring of seven beta"]
    check(s, "alpha7 beta7: symmetries, trees, up to symmetry", [7, 7718355393, 1102622199], [ab["symmetries"], ab["assembly_trees"], ab["up_to_symmetry"]])
    check(s, "alpha7 beta7: alpha-alpha dimer, one copy and any copy", [0.12, 0.67], [round(ab["one_copy"], 2), round(ab["any_copy"], 2)])
    names7 = [f"s{i + 1}" for i in range(7)]; v7 = symmetry(Model(names7, [(names7[i], names7[(i + 1) % 7]) for i in range(7)]), [names7])
    check(s, "ring of seven recomputed by the tool", [14, 462, 34], [v7["symmetries"], v7["assembly_trees"], v7["trees_up_to_symmetry"]])
    # fixed Weisfeiler-Lehman features in place of the learned encoder of PCJ-GFN (Section 3.7; Supplementary Section S10.7): stored runs
    wd = os.path.join(res, "neural", "results_wl"); wl = [json.load(open(os.path.join(wd, f"recursive_flow_wl_{k}.json"))) for k in (22, 23, 24)]
    check(s, "WL features on 7ARC: mean total variation, three seeds", [0.034, 0.034, 0.033], [round(r["arc"]["mean_tv"], 3) for r in wl])
    check(s, "WL features on 7ARC: divergence between tree distributions (nats)", [0.04, 0.04, 0.03], [round(r["arc"]["kl_trees_nats"], 2) for r in wl])
    check(s, "WL features on 7ARC: effective sample size (%)", [92, 93, 93], [round(100 * r["importance"]["ESS"] / r["importance"]["samples"]) for r in wl])
    check(s, "WL features on 7ARC: minutes of training", [18, 18, 18], [round(r["train_seconds"] / 60) for r in wl])
    check(s, "WL features: parameters used", 12289, wl[0]["parameters_used"])
    sc = [json.load(open(os.path.join(res, "neural", "results_rerun", "recursive_flow_scalars_22.json")))] + [json.load(open(os.path.join(wd, f"recursive_flow_scalars_{k}.json"))) for k in (23, 24)]
    check(s, "four numbers on 7ARC: mean total variation, three seeds", [0.051, 0.050, 0.052], [round(r["arc"]["mean_tv"], 3) for r in sc])
    b3 = json.load(open(os.path.join(wd, "recursive_flow_wl_beta3_22.json")))
    check(s, "WL features, scores tripled: mean total variation, divergence, effective sample size", [0.102, 0.30, 54], [round(b3["arc"]["mean_tv"], 3), round(b3["arc"]["kl_trees_nats"], 2), round(100 * b3["importance"]["ESS"] / b3["importance"]["samples"])])
    sw = os.path.join(res, "sweep"); got = []
    for key in ("n12_d0.25", "n12_d1", "n12_d2", "n16_d0.25", "n16_d1", "n16_d2"):
        got.append([round(json.load(open(os.path.join(sw, dr, f"{kind}_{key}_b1_g0.json")))["flow"]["mean_tv"], 3) for kind, dr in (("gfn", "results"), ("gfn_wl", "results_wl"), ("gfn_noenc", "results"))])
    check(s, "synthetic networks, 15 minutes: encoder, WL features, four numbers", [[0.006, 0.012, 0.051], [0.028, 0.021, 0.044], [0.020, 0.016, 0.033], [0.013, 0.012, 0.064], [0.071, 0.037, 0.068], [0.111, 0.073, 0.060]], got)
    # Weisfeiler-Lehman labels for the output of the sampler (Supplementary Section S10.7): stored runs of symmetry_gfn/wl_grouping.py
    gd = os.path.join(res, "symmetry_gfn", "results"); G = {k: json.load(open(os.path.join(gd, f"{k}_22.json"))) for k in ("hb_gfn_wl", "ring7_gfn_wl", "stack3_gfn_wl", "stack5_gfn_wl", "stack7_gfn_wl", "a7b7_gfn_wl", "a7b7_gfn", "a7b7_gfn_noenc")}
    check(s, "WL pathway labels equal the classes under the symmetries (haemoglobin, ring of 7, stacked rings of 3 and 5)", [[9, 9], [34, 34], [39, 39], [38629, 38629]],
          [[G[k]["tree_classes"]["classes_under_the_symmetries"], G[k]["tree_classes"]["weisfeiler_lehman_tree_labels"]] for k in ("hb_gfn_wl", "ring7_gfn_wl", "stack3_gfn_wl", "stack5_gfn_wl")])
    check(s, "no WL label joins two classes (subcomplexes and pathways, all six complexes)", 0, sum(G[k]["subcomplex_labels"]["labels_joining_several_symmetry_classes"] + G[k]["tree_classes"]["labels_joining_several_classes"] for k in G))
    check(s, "two stacked rings of 7: trees, subcomplexes, WL classes", [2220473864, 3993, 178], [G["stack7_gfn_wl"]["assembly_trees"], G["stack7_gfn_wl"]["subcomplex_labels"]["subcomplexes"], G["stack7_gfn_wl"]["subcomplex_labels"]["weisfeiler_lehman_labels"]])
    check(s, "alpha7 beta7 with scores: subcomplexes, WL classes, classes under the symmetries", [6093, 873, 873], [G["a7b7_gfn_wl"]["subcomplex_labels"][k] for k in ("subcomplexes", "weisfeiler_lehman_labels", "classes_under_the_symmetries")])
    check(s, "alpha7 beta7, 15 minutes: mean total variation of WL features, encoder, four numbers", [0.028, 0.037, 0.036], [round(G[k]["flow"]["mean_tv"], 3) for k in ("a7b7_gfn_wl", "a7b7_gfn", "a7b7_gfn_noenc")])
    check(s, "alpha7 beta7, classes of intermediates: number, largest error, correlation", [872, 0.010, 0.9998], [G["a7b7_gfn_wl"]["intermediate_classes"]["classes"], round(G["a7b7_gfn_wl"]["intermediate_classes"]["max_abs_error"], 3), round(G["a7b7_gfn_wl"]["intermediate_classes"]["correlation"], 4)])
    check(s, "two stacked rings of 7: mean total variation, largest error over classes of intermediates", [0.028, 0.022], [round(G["stack7_gfn_wl"]["flow"]["mean_tv"], 3), round(G["stack7_gfn_wl"]["intermediate_classes"]["max_abs_error"], 3)])
    hbr = {r["example"]: r for r in G["hb_gfn_wl"]["intermediate_classes"]["rows"]}
    check(s, "haemoglobin dimers in any copy, sampler against exact", [[0.399, 0.399], [0.358, 0.358], [0.140, 0.140], [0.131, 0.131]], [[round(hbr[k]["exact_any_copy"], 3), round(hbr[k]["gfn_any_copy"], 3)] for k in ("A+B", "B+C", "B+D", "A+C")])
    check(s, "learned log F of symmetric subcomplexes differs by less than 1e-5 (idealised complexes)", True, all(G[k]["policy_symmetry"]["max_difference_of_log_flow_between_symmetric_subcomplexes"] < 1e-5 for k in G if not k.startswith("hb")))
    lim = json.load(open(os.path.join(gd, "wl_limits.json")))
    check(s, "prism and K3,3: assembly trees, same WL label, same description", [393, 450, True, 0.0], [lim["prism_and_K33"]["assembly_trees_prism"], lim["prism_and_K33"]["assembly_trees_K33"], lim["prism_and_K33"]["same_weisfeiler_lehman_label"], lim["prism_and_K33"]["largest_difference_of_description"]])
    check(s, "prism and K3,3: gap of exact log Z and the bound on the error", [0.135, 0.068], [round(lim["prism_and_K33"]["gap_of_exact_logZ"], 3), round(lim["prism_and_K33"]["lower_bound_on_error_of_log_F_on_one_of_them"], 3)])
    check(s, "one WL description never covers two exact values on the complexes of the article (7ARC and six with repeated subunits)", True, all(lim[k]["largest_gap_of_exact_logZ_within_a_description"] < 1e-9 for k in ("7ARC", "hb", "ring7", "stack3", "stack5", "stack7", "a7b7")))
    check(s, "7ARC: subcomplexes of more than one subunit and distinct WL descriptions", [30830, 30827], [lim["7ARC"]["subcomplexes"], lim["7ARC"]["distinct_descriptions"]])
    # proposing the copies and the distance between two complexes (Supplementary Section S12)
    from pcjigsaw.analyse import suggest_same, compare_complexes, symmetry as _sym
    hset = read_model(os.path.join(ex, "haemoglobin_2qsp_interfaces.csv"), dependencies=[(("A", "C"), "B"), (("A", "C"), "D")])
    hone = read_model(os.path.join(ex, "haemoglobin_2qsp_interfaces.csv"), dependencies=[("A", "B"), ("A", "D")])
    kinds = {frozenset(e): k for e, k in zip([("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D"), ("C", "D")], ["a1b1", "aa", "a1b2", "a1b2", "bb", "a1b1"])}
    vs, vo = _sym(hset, [["A", "C"], ["B", "D"]], kinds), _sym(hone, [["A", "C"], ["B", "D"]], kinds)
    check(s, "haemoglobin with a rule on any alpha copy, and on one named copy: trees, symmetries, trees up to symmetry", [[12, 2, 7], [6, 1, 6]],
          [[v["assembly_trees"], v["symmetries"], v["trees_up_to_symmetry"]] for v in (vs, vo)])
    hbm = read_model(os.path.join(ex, "haemoglobin_2qsp_interfaces.csv"), score_column="atom_pairs")
    sg = suggest_same(hbm, kinds={"A": "alpha", "C": "alpha", "B": "beta", "D": "beta"}); dp = _sym(hbm, [["A", "C"], ["B", "D"]])["departure_from_symmetry"]
    check(s, "haemoglobin: proposed copies; largest difference within the groups", [["A+C", "B+D"], 0.025, 0.012], [sg["same_argument"]] + [round(r["largest_difference_within"], 3) for r in sg["groups"]])
    check(s, "haemoglobin: departure from exact symmetry (scores, descriptions)", [0.124, 0.025], [round(dp["largest_relative_difference_of_scores"], 3), round(dp["largest_difference_of_descriptions"], 3)])
    wd = json.load(open(os.path.join(res, "wl_distance", "wl_distance_checks.json")))
    check(s, "WL distance: 0 for renamed copies and for the prism against K3,3", 0.0, max(list(wd["renamed_copy"].values()) + [wd["prism_against_K33"]]))
    r7 = {r["interfaces_removed"]: r for r in wd["7ARC_with_interfaces_removed"]}
    check(s, "WL distance (relative) on 7ARC with 1, 8, 32 of 46 interfaces removed", [0.012, 0.063, 0.19], [round(r7[1]["mean"], 3), round(r7[8]["mean"], 3), round(r7[32]["mean"], 2)])
    check(s, "7ARC, subunits nearest to themselves with 1, 2, 4 interfaces removed", [0.98, 0.94, 0.77], [round(r7[k]["subunits_nearest_to_themselves"], 2) for k in (1, 2, 4)])
    e3 = wd["eIF3_literature_against_AlphaFold3"]
    pt = [r for r in e3["intermediates"]["largest_changes_of_support"] if r["subunits"] == ["Prt1", "Tif32"]][0]
    check(s, "eIF3: support of the Prt1-Tif32 dimer, literature network and AlphaFold 3 network", [0.36, 0.17], [round(pt["support_here"], 2), round(pt["support_in_the_other"], 2)])
    check(s, "eIF3 literature against AlphaFold 3: relative distance; interfaces in both, only in AlphaFold 3; intermediates in both, only AlphaFold 3", [0.164, 4, 3, 9, 11],
          [round(e3["relative_distance"], 3), e3["interfaces_in_both"], len(e3["interfaces_only_in_AlphaFold3"]), e3["intermediates"]["possible_in_both"], e3["intermediates"]["possible_only_in_the_other"]])
    # held-out complexes: do interface scores improve the ranking of reported intermediates? (Supplementary Section S7)
    hd = os.path.join(res, "heldout"); ho = json.load(open(os.path.join(hd, "heldout_test.json")))["summary"]; hall = ho["all"]
    check(s, "held-out test, ten complexes: scores better, uniform better, ties; sign test p", [6, 2, 2, 0.29], [hall["scores_better"], hall["uniform_better"], hall["ties"], round(hall["sign_test_two_sided_p"], 2)])
    check(s, "held-out test: mean percentile with scores and with uniform weights; set A and set B", [[0.74, 0.69], [0.71, 0.64], [0.79, 0.76]], [[round(ho[k]["mean_percentile_scores"], 2), round(ho[k]["mean_percentile_uniform"], 2)] for k in ("all", "set_A", "set_B")])
    hc = json.load(open(os.path.join(hd, "heldout_test.json")))["complexes"]
    check(s, "held-out test: complexes above the middle (0.5), with scores and with uniform weights", [10, 9], [sum(v["mean_percentile_scores"] > 0.5 for v in hc.values()), sum(v["mean_percentile_uniform"] > 0.5 for v in hc.values())])
    co = json.load(open(os.path.join(hd, "cohesion_test.json")))["summary"]["heldout_all"]
    check(s, "weight on intermediates, lambda 0.5, 1, 2: complexes better and worse than uniform", [[3, 7], [2, 8], [2, 8]], [[co[k]["better_than_uniform"], co[k]["worse"]] for k in ("0.5", "1.0", "2.0")])
    ca = json.load(open(os.path.join(hd, "calibrated_test.json")))
    check(s, "weight on intermediates calibrated on the pilot: lambda; held-out better, worse, ties", [0.02, 2, 6, 2], [ca["chosen_lambda"], ca["summary"]["weighted_better"], ca["summary"]["uniform_better"], ca["summary"]["ties"]])
    es = json.load(open(os.path.join(hd, "early_strong_test.json")))["summary"]
    check(s, "interfaces that close early are larger: complexes as predicted, opposite, total; sign test p; held-out alone", [15, 2, 19, 0.002, 9, 1],
          [es["all"]["negative_as_predicted"], es["all"]["positive"], es["all"]["complexes"], round(es["all"]["sign_test_two_sided_p"], 3), es["heldout"]["negative_as_predicted"], es["heldout"]["positive"]])
    sp = json.load(open(os.path.join(hd, "species_test.json"))); ur, hb2, pol = sp["1KRA|2UBP"], sp["2QSP|2HHB"], sp["4IGC, the two polymerases of the crystal"]
    check(s, "WL distance, urease of two bacteria: distance, nearest other complex, subunits matched to the same kind", [0.007, 0.17, 9, 9], [round(ur["relative_distance"], 3), round(min(ur["nearest_other_to_first"][1], ur["nearest_other_to_second"][1]), 2), ur["matched_to_the_same_kind"], ur["subunits"]])
    check(s, "WL distance, the two polymerases of 4IGC and haemoglobin of two species; nearest other complex of bovine haemoglobin", [0.04, 6, 0.065, "2E9X", 0.006],
          [round(pol["relative_distance"], 2), pol["matched_to_the_same_kind"], round(hb2["relative_distance"], 3), hb2["nearest_other_to_first"][0], round(hb2["nearest_other_to_first"][1], 3)])
    ev = json.load(open(os.path.join(hd, "evolution_test.json"))); rd = ev["relative_distance"]; su = ev["rules_2_and_3_summary"]; pk = ev["proteasome_interfaces_by_kind"]
    check(s, "WL distance over large evolutionary distances: proteasome (cattle-man, yeast-cattle, archaeon-yeast, nearest outside), polymerase (two bacteria, archaeon-yeast)", [0.002, 0.011, 0.021, 0.35, 0.045, 0.076],
          [round(rd["1IRU|4R3O"], 3), round(rd["1IRU|1RYP"], 3), round(rd["1PMA|1RYP"], 3), round(min(v["nearest_outside"][1] for v in ev["nearest"].values() if v["family"] == "proteasome"), 2), round(rd["1IW7|4IGC"], 3), round(rd["1WCM|2WAQ"], 3)])
    check(s, "interfaces across species: pairs, lowest Spearman, unshared interfaces and how many are below the median of the shared; alpha-alpha over alpha-beta in archaeon, Rhodococcus, man", [8, 0.8, 12, 12, 4.6, 1.0, 2.7],
          [su["pairs"], round(su["spearman_min"], 2), su["unshared_interfaces"], su["unshared_below_the_median_of_the_shared"], round(pk["1PMA"]["alpha-alpha over alpha-beta"], 1), round(pk["1Q5Q"]["alpha-alpha over alpha-beta"], 1), round(pk["4R3O"]["alpha-alpha over alpha-beta"], 1)])
    hbv = ev["haemoglobin"]
    check(s, "haemoglobin of man and shark, both deoxy: distance, nearest other complex, chains matched to the same kind; cattle against man; alpha-alpha contact in shark, deoxy and with CO", [0.006, 0.045, 4, 0.065, 117, 80],
          [round(hbv["relative_distance"]["2HHB|1GCV"], 3), round(min(hbv["nearest_other_complex"]["2HHB"][1], hbv["nearest_other_complex"]["1GCV"][1]), 3), hbv["man_and_shark_matched_to_the_same_kind"], round(hbv["relative_distance"]["2QSP|2HHB"], 3),
           hbv["sizes"]["1GCV, shark, deoxy"]["A-C"], hbv["sizes"]["1GCW, shark, with CO"]["A-C"]])
    ps = json.load(open(os.path.join(res, "composition", "pilot_sensitivity.json")))
    hold = {(p, r["intermediate"]): r["same_side_up_to_gamma"] for p, c in ps.items() for r in c["intermediates"]}
    check(s, "pilot: firm cases hold up to gamma 0.5-0.6", [0.6, 0.6, 0.6, 0.5], [hold[k] for k in (("2AZE", "AB"), ("2QSP", "AB"), ("2QSP", "CD"), ("2E9X", "BD"))])
    check(s, "pilot: complexes independent of the scores", 3, sum(all(r["enriched"] is None for r in c["intermediates"]) for c in ps.values()))


SECTIONS: Dict[str, Callable[[], None]] = {
    "eif3": sec_eif3, "additivity": sec_additivity, "deletion": sec_deletion,
    "attribution": sec_attribution, "cases": sec_cases, "cryoem": sec_cryoem, "tool": sec_tool,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=list(SECTIONS) + ["all"], default="all")
    args = ap.parse_args()
    todo = SECTIONS if args.section == "all" else {args.section: SECTIONS[args.section]}
    for fn in todo.values():
        fn()

    width = max(len(c) for _, c, _, _, _ in RESULTS) + 2
    cur = None
    for sec, claim, exp, got, ok in RESULTS:
        if sec != cur:
            print(f"\n{sec.upper()}")
            print("-" * (width + 34))
            cur = sec
        mark = "PASS" if ok else "FAIL"
        print(f"  {mark}  {claim:<{width}} expected {str(exp):>10}   got {str(got):>10}")
    n = len(RESULTS)
    bad = [r for r in RESULTS if not r[4]]
    print("\n" + "=" * (width + 36))
    print(f"  {n - len(bad)}/{n} checks passed"
          + ("" if not bad else f"   -- {len(bad)} FAILED"))
    print("=" * (width + 36))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
