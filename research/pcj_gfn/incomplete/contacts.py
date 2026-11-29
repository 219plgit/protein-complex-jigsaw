"""Interface networks from mmCIF coordinates: protein chains, heavy atoms, chain pairs with at least three residue pairs within 5 A.
Minimal reader of the _atom_site loop (no external structure library)."""
import re, sys, collections
import numpy as np
from scipy.spatial import cKDTree
TOK = re.compile(r"""'((?:[^']|'(?=\S))*)'|"((?:[^"]|"(?=\S))*)"|(\S+)""")
def atom_site(path):
    lines = open(path, errors="replace").read().split("\n"); i = 0; cols = []; rows = []
    while i < len(lines):
        if lines[i].strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith("_atom_site."):
            i += 1
            while lines[i].startswith("_atom_site."): cols.append(lines[i].strip().split(".")[1]); i += 1
            while i < len(lines) and lines[i] and not lines[i].startswith(("#", "loop_", "_", "data_")):
                t = [a or b or c for a, b, c in TOK.findall(lines[i])]
                if len(t) == len(cols): rows.append(t)
                i += 1
            break
        i += 1
    return cols, rows
def chains(path, id_col="auth_asym_id", min_res=20):
    cols, rows = atom_site(path); c = {k: j for j, k in enumerate(cols)}
    if "pdbx_PDB_model_num" in c:
        first = rows[0][c["pdbx_PDB_model_num"]]; rows = [r for r in rows if r[c["pdbx_PDB_model_num"]] == first]
    out = collections.OrderedDict()
    for r in rows:
        if r[c["group_PDB"]] != "ATOM" or r[c["type_symbol"]] in ("H", "D"): continue
        if c.get("label_alt_id") is not None and r[c["label_alt_id"]] not in (".", "?", "A"): continue
        ch = r[c[id_col]]; out.setdefault(ch, []).append((r[c["label_seq_id"]], float(r[c["Cartn_x"]]), float(r[c["Cartn_y"]]), float(r[c["Cartn_z"]])))
    return collections.OrderedDict((k, v) for k, v in out.items() if len({a[0] for a in v}) >= min_res)
def interfaces(ch, cutoff=5.0, min_pairs=3):
    names = list(ch); xyz = {k: np.array([a[1:] for a in v]) for k, v in ch.items()}; res = {k: [a[0] for a in v] for k, v in ch.items()}; tree = {k: cKDTree(xyz[k]) for k in names}; E = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = tree[a].query_ball_tree(tree[b], cutoff); n_atom = sum(len(p) for p in pairs)
            if not n_atom: continue
            rp = {(res[a][x], res[b][y]) for x, ys in enumerate(pairs) for y in ys}
            E.append(dict(a=a, b=b, atom_pairs=n_atom, residue_pairs=len(rp), accepted=len(rp) >= min_pairs))
    return names, E
if __name__ == "__main__":
    for p in sys.argv[1:]:
        ch = chains(p); names, E = interfaces(ch)
        print(p.split("/")[-1], {k: len({a[0] for a in v}) for k, v in ch.items()}); [print("   ", e) for e in E]
