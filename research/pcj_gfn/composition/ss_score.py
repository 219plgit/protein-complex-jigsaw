"""Does the composition of an interface (helix / strand / other) say something its size does not?
Nine pilot complexes: for every interface, the fraction of contacting residues in helices and strands (annotations of the deposited file);
then exact supports of the provisional reference intermediates with the interface score taken from size, or from helix content."""
import sys, os, json, math, itertools, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.spatial import cKDTree
from contacts import chains, TOK
D = sys.argv[1]
SEL = {"2BQ1": ("E", "F", "I", "J")}
QUERY = {"1A0R": ["BG"], "1IKN": ["AC"], "1VCB": ["AB"], "2AZE": ["AB"], "2E9X": ["BD", "ABD"], "1KF6": ["CD", "BCD"], "2BQ1": ["EF", "IJ"], "2QSP": ["AB", "CD"], "3FH6": ["AB"]}
def loop(path, cat):
    lines = open(path, errors="replace").read().split("\n"); i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith(cat + "."):
            i += 1; cols = []; rows = []
            while lines[i].startswith(cat + "."): cols.append(lines[i].strip().split(".")[1]); i += 1
            while i < len(lines) and lines[i] and not lines[i].startswith(("#", "loop_", "_", "data_")):
                t = [a or b or c for a, b, c in TOK.findall(lines[i])]
                if len(t) == len(cols): rows.append(dict(zip(cols, t)))
                i += 1
            return rows
        i += 1
    # single-record category written as key-value pairs
    kv = {}
    for l in lines:
        if l.startswith(cat + "."):
            t = [a or b or c for a, b, c in TOK.findall(l)]
            if len(t) == 2: kv[t[0].split(".")[1]] = t[1]
    return [kv] if kv else []
def secondary(path):
    ss = {}
    for r in loop(path, "_struct_conf"):
        if r.get("conf_type_id", "").startswith("HELX"):
            for q in range(int(r["beg_label_seq_id"]), int(r["end_label_seq_id"]) + 1): ss[(r["beg_auth_asym_id"], str(q))] = "H"
    for r in loop(path, "_struct_sheet_range"):
        for q in range(int(r["beg_label_seq_id"]), int(r["end_label_seq_id"]) + 1): ss.setdefault((r["beg_auth_asym_id"], str(q)), "E")
    return ss
def trees(S, nb):
    """all binary assembly trees of the set S (bitmask): each a frozenset of (A, B) merges"""
    if S & (S - 1) == 0: return [frozenset()]
    out = []; low = S & -S; sub = (S - 1) & S
    while sub:
        if sub & low and conn(sub, nb) and conn(S ^ sub, nb) and any(nb[i] & (S ^ sub) for i in bits(sub)):
            for a in trees(sub, nb):
                for b in trees(S ^ sub, nb): out.append(a | b | {(sub, S ^ sub)})
        sub = (sub - 1) & S
    return out
def bits(m): return [i for i in range(m.bit_length()) if m >> i & 1]
def conn(m, nb):
    seen = m & -m; todo = [seen.bit_length() - 1]
    while todo:
        x = nb[todo.pop()] & m & ~seen
        for j in bits(x): seen |= 1 << j; todo.append(j)
    return seen == m
out = {}
for pdb in QUERY:
    f = os.path.join(D, pdb + "-assembly1.cif"); ch = chains(f)
    if pdb in SEL: ch = type(ch)((k, v) for k, v in ch.items() if k in SEL[pdb])
    ss = secondary(os.path.join(D, pdb + ".cif")); names = list(ch); n = len(names)
    xyz = {k: np.array([a[1:] for a in v]) for k, v in ch.items()}; res = {k: [a[0] for a in v] for k, v in ch.items()}; tr = {k: cKDTree(xyz[k]) for k in names}; E = []
    for i, a in enumerate(names):
        for j in range(i + 1, n):
            b = names[j]; pairs = tr[a].query_ball_tree(tr[b], 5.0); na = sum(len(p) for p in pairs)
            ra = {res[a][x] for x, ys in enumerate(pairs) if ys}; rb = {res[b][y] for ys in pairs for y in ys}; rp = {(res[a][x], res[b][y]) for x, ys in enumerate(pairs) for y in ys}
            if len(rp) < 3: continue
            lab = [ss.get((a.split("-")[0], r), "O") for r in ra] + [ss.get((b.split("-")[0], r), "O") for r in rb]
            E.append(dict(i=i, j=j, name=a + "-" + b, atom_pairs=na, residues=len(lab), helix=lab.count("H") / len(lab), strand=lab.count("E") / len(lab)))
    frac_all = collections.Counter(ss.get((k.split("-")[0], r), "O") for k in names for r in set(res[k])); tot = sum(frac_all.values())
    nb = [0] * n
    for e in E: nb[e["i"]] |= 1 << e["j"]; nb[e["j"]] |= 1 << e["i"]
    T = trees((1 << n) - 1, nb); q = [sum(1 << names.index(c) for c in s) for s in QUERY[pdb]]
    def z(key, f=lambda v: v):
        v = np.array([f(e[key]) for e in E]); return np.clip((v - v.mean()) / max(v.std(), 1e-9), -1.5, 1.5) if len(E) > 1 and v.std() > 0 else np.zeros(len(E))
    def support(score):
        if score is None: w = np.ones(len(T))
        else:
            w = []
            for t in T:
                lw = 0.0
                for A, B in t:
                    c = [score[k] for k, e in enumerate(E) if (A >> e["i"] & 1 and B >> e["j"] & 1) or (B >> e["i"] & 1 and A >> e["j"] & 1)]; lw += np.mean(c) * math.log1p(len(c))
                w.append(math.exp(lw))
            w = np.array(w)
        hit = np.array([all(any(A == m or B == m for A, B in t) for m in q) for t in T]); p = w / w.sum()
        return float(p[hit].sum()), float(1 / (p ** 2).sum())
    loops = len(E) - n + 1; rec = dict(chains=names, interfaces=E, trees=len(T), loops=loops, helix_all=frac_all["H"] / tot, strand_all=frac_all["E"] / tot)
    for name, sc in (("uniform", None), ("size", z("atom_pairs", math.log1p)), ("helix", z("helix")), ("regular", z("helix") * 0 + z("strand") * 0 if False else None)):
        if name == "regular":
            for e in E: e["regular"] = e["helix"] + e["strand"]
            sc = z("regular")
        rec[name] = dict(zip(("support", "neff"), support(sc)))
    out[pdb] = rec
    print(f"{pdb} chains {''.join(names) if all(len(x)==1 for x in names) else names} trees {len(T)} loops {loops} | whole chains helix {rec['helix_all']:.2f} strand {rec['strand_all']:.2f}")
    for e in E: print(f"    {e['name']:8s} atom pairs {e['atom_pairs']:5d}  interface residues {e['residues']:3d}  helix {e['helix']:.2f}  strand {e['strand']:.2f}")
    print("    support of reference " + "+".join(QUERY[pdb]) + ": " + "  ".join(f"{k} {rec[k]['support']:.3f} (Neff {rec[k]['neff']:.1f})" for k in ("uniform", "size", "helix", "regular")))
json.dump(out, open(os.path.join(HERE, "ss_score.json"), "w"), indent=1)
