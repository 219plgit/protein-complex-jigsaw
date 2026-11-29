"""Interface networks of 7ARC (peripheral arm) and 7ARD (complete complex I of Polytomella) from coordinates, with the rule of the paper:
heavy atoms within 5 A; a chain pair is an interface when each chain has at least three residues in contact. Chain names from the entity records."""
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE if os.path.exists(os.path.join(HERE, "contacts.py")) else os.path.join(HERE, "..", "incomplete"))
import numpy as np
from scipy.spatial import cKDTree
from contacts import chains, TOK
D = sys.argv[1]
def loop(path, cat):
    lines = open(path, errors="replace").read().split("\n"); i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith(cat + "."):
            i += 1; cols = []; rows = []; buf = []
            while lines[i].startswith(cat + "."): cols.append(lines[i].strip().split(".")[1]); i += 1
            while i < len(lines) and not lines[i].startswith(("#", "loop_", "data_")) and not (lines[i].startswith("_") and not buf):
                if lines[i].startswith(";"):
                    j = i + 1; txt = [lines[i][1:]]
                    while not lines[j].startswith(";"): txt.append(lines[j]); j += 1
                    buf.append(" ".join(txt).strip()); i = j + 1
                else:
                    buf += [a or b or c for a, b, c in TOK.findall(lines[i])]; i += 1
                while len(buf) >= len(cols): rows.append(dict(zip(cols, buf[:len(cols)]))); buf = buf[len(cols):]
            return rows
        i += 1
    return []
out = {}
for pdb in ("7ARC", "7ARD"):
    f = os.path.join(D, pdb + ".cif"); ent = {r["id"]: r.get("pdbx_description", "?") for r in loop(f, "_entity")}; nm = {}
    for r in loop(f, "_entity_poly"):
        for c in r["pdbx_strand_id"].split(","): nm[c.strip()] = ent[r["entity_id"]]
    ch = chains(f); names = list(ch); xyz = {k: np.array([a[1:] for a in v]) for k, v in ch.items()}; res = {k: [a[0] for a in v] for k, v in ch.items()}; tr = {k: cKDTree(xyz[k]) for k in names}; E = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = tr[a].query_ball_tree(tr[b], 5.0); na = sum(len(p) for p in pairs)
            if not na: continue
            ra = {res[a][x] for x, ys in enumerate(pairs) if ys}; rb = {res[b][y] for ys in pairs for y in ys}
            if len(ra) >= 3 and len(rb) >= 3: E.append(dict(a=a, b=b, protein_a=nm.get(a, "?"), protein_b=nm.get(b, "?"), residues_a=len(ra), residues_b=len(rb), atom_pairs=na))
    out[pdb] = dict(chains={c: nm.get(c, "?") for c in ch}, residues={c: len(set(res[c])) for c in ch}, interfaces=E)
    print(pdb, "chains", len(ch), "interfaces", len(E), "independent loops", len(E) - len(ch) + 1)
json.dump(out, open(os.path.join(HERE, "c1_contacts.json"), "w"), indent=1)
