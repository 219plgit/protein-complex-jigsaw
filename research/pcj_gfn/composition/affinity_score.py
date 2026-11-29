"""Interface scores built from descriptors used to predict binding affinity: number of polar-apolar residue contacts, and number of Tyr, Gly, Ser
residues in contact. Nine pilot complexes: exact support of the reference events with each score (same join weight as ss_score.py)."""
import sys, os, json, math, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from contacts import atom_site
D = sys.argv[1]; POLAR = set("ASP GLU LYS ARG HIS ASN GLN SER THR TYR".split()); YGS = {"TYR", "GLY", "SER"}
SEL = {"2BQ1": ("E", "F", "I", "J")}
QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
def bits(m): return [i for i in range(m.bit_length()) if m >> i & 1]
def conn(m, nb):
    seen = m & -m; todo = [seen.bit_length() - 1]
    while todo:
        x = nb[todo.pop()] & m & ~seen
        for j in bits(x): seen |= 1 << j; todo.append(j)
    return seen == m
def trees(S, nb):
    if S & (S - 1) == 0: return [frozenset()]
    out = []; low = S & -S; sub = (S - 1) & S
    while sub:
        if sub & low and conn(sub, nb) and conn(S ^ sub, nb) and any(nb[i] & (S ^ sub) for i in bits(sub)):
            for a in trees(sub, nb):
                for b in trees(S ^ sub, nb): out.append(a | b | {(sub, S ^ sub)})
        sub = (sub - 1) & S
    return out
out = {}; allE = []
for pdb in QUERY:
    cols, at = atom_site(os.path.join(D, pdb + "-assembly1.cif")); c = {k: j for j, k in enumerate(cols)}
    if "pdbx_PDB_model_num" in c: at = [r for r in at if r[c["pdbx_PDB_model_num"]] == at[0][c["pdbx_PDB_model_num"]]]
    ch = collections.OrderedDict()
    for r in at:
        if r[c["group_PDB"]] != "ATOM" or r[c["type_symbol"]] in ("H", "D") or r[c["label_alt_id"]] not in (".", "?", "A"): continue
        ch.setdefault(r[c["auth_asym_id"]], []).append(((r[c["label_seq_id"]], r[c["label_comp_id"]]), float(r[c["Cartn_x"]]), float(r[c["Cartn_y"]]), float(r[c["Cartn_z"]])))
    ch = collections.OrderedDict((k, v) for k, v in ch.items() if len({a[0] for a in v}) >= 20 and (pdb not in SEL or k in SEL[pdb])); names = list(ch); n = len(names)
    tr = {k: cKDTree(np.array([a[1:] for a in v])) for k, v in ch.items()}; E = []
    for i, a in enumerate(names):
        for j in range(i + 1, n):
            b = names[j]; pairs = tr[a].query_ball_tree(tr[b], 5.0); na = sum(len(p) for p in pairs)
            rp = {(ch[a][x][0], ch[b][y][0]) for x, ys in enumerate(pairs) for y in ys}
            if len(rp) < 3: continue
            res = {p for p, _ in rp} | {("b",) + q for _, q in rp}
            E.append(dict(pdb=pdb, i=i, j=j, name=a + "-" + b, atom_pairs=na, residue_pairs=len(rp), polar_apolar=sum((p[1] in POLAR) != (q[1] in POLAR) for p, q in rp),
                          apolar_apolar=sum(p[1] not in POLAR and q[1] not in POLAR for p, q in rp), ygs=sum(r[-1] in YGS for r in res)))
    allE += E; nb = [0] * n
    for e in E: nb[e["i"]] |= 1 << e["j"]; nb[e["j"]] |= 1 << e["i"]
    T = trees((1 << n) - 1, nb); q = [sum(1 << names.index(x) for x in s) for s in QUERY[pdb]]
    def z(key):
        v = np.array([math.log1p(e[key]) for e in E]); return np.clip((v - v.mean()) / v.std(), -1.5, 1.5) if len(E) > 1 and v.std() > 0 else np.zeros(len(E))
    def support(score):
        w = []
        for t in T:
            lw = 0.0
            for A, B in t:
                cc = [score[k] for k, e in enumerate(E) if (A >> e["i"] & 1 and B >> e["j"] & 1) or (B >> e["i"] & 1 and A >> e["j"] & 1)]; lw += np.mean(cc) * math.log1p(len(cc))
            w.append(math.exp(lw))
        w = np.array(w); hit = np.array([all(any(A == m or B == m for A, B in t) for m in q) for t in T]); return float((w / w.sum())[hit].sum())
    rec = dict(trees=len(T), loops=len(E) - n + 1, uniform=support(np.zeros(len(E))), **{k: support(z(k)) for k in ("atom_pairs", "polar_apolar", "apolar_apolar", "ygs")})
    out[pdb] = rec; print(pdb, "loops", rec["loops"], " ".join(f"{k} {rec[k]:.3f}" for k in ("uniform", "atom_pairs", "polar_apolar", "apolar_apolar", "ygs")))
sp = lambda k: [round(float(x), 2) for x in spearmanr([e["atom_pairs"] for e in allE], [e[k] for e in allE])]
out["spearman_with_size"] = {k: sp(k) for k in ("polar_apolar", "apolar_apolar", "ygs")}; print(len(allE), out["spearman_with_size"])
out["interfaces"] = allE; json.dump(out, open(os.path.join(HERE, "affinity_score.json"), "w"), indent=1)
