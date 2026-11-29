"""Is a smaller interface more polar? Nine pilot complexes and 1AJ8: for every interface, the fraction of contacting residues that are
polar or charged (D E K R H N Q S T Y), against interface size; also with helix and strand content."""
import sys, os, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from contacts import atom_site
D = sys.argv[1]; POLAR = set("ASP GLU LYS ARG HIS ASN GLN SER THR TYR".split())
SEL = {"2BQ1": ("E", "F", "I", "J")}; SS = json.load(open(os.path.join(HERE, "ss_score.json"))); rows = []
for pdb in ["1A0R", "1IKN", "1VCB", "2AZE", "2E9X", "1KF6", "2BQ1", "2QSP", "3FH6", "1AJ8"]:
    cols, at = atom_site(os.path.join(D, pdb + "-assembly1.cif")); c = {k: j for j, k in enumerate(cols)}
    if "pdbx_PDB_model_num" in c: at = [r for r in at if r[c["pdbx_PDB_model_num"]] == at[0][c["pdbx_PDB_model_num"]]]
    ch = collections.OrderedDict()
    for r in at:
        if r[c["group_PDB"]] != "ATOM" or r[c["type_symbol"]] in ("H", "D"): continue
        if r[c["label_alt_id"]] not in (".", "?", "A"): continue
        ch.setdefault(r[c["auth_asym_id"]], []).append(((r[c["label_seq_id"]], r[c["label_comp_id"]]), float(r[c["Cartn_x"]]), float(r[c["Cartn_y"]]), float(r[c["Cartn_z"]])))
    ch = {k: v for k, v in ch.items() if len({a[0] for a in v}) >= 20 and (pdb not in SEL or k in SEL[pdb])}; names = list(ch)
    tr = {k: cKDTree(np.array([a[1:] for a in v])) for k, v in ch.items()}; allres = {a[0] for v in ch.values() for a in v}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = tr[a].query_ball_tree(tr[b], 5.0); na = sum(len(p) for p in pairs)
            ra = {ch[a][x][0] for x, ys in enumerate(pairs) if ys}; rb = {ch[b][y][0] for ys in pairs for y in ys}
            if len({(x, y) for x in ra for y in rb}) < 3 or len(ra) * len(rb) == 0: continue
            rp = {(ch[a][x][0], ch[b][y][0]) for x, ys in enumerate(pairs) for y in ys}
            if len(rp) < 3: continue
            lab = [r[1] for r in ra] + [r[1] for r in rb]; e = next((e for e in SS.get(pdb, {}).get("interfaces", []) if e["name"] == a + "-" + b), {})
            rows.append(dict(pdb=pdb, name=a + "-" + b, atom_pairs=na, residues=len(lab), polar=sum(x in POLAR for x in lab) / len(lab), helix=e.get("helix"), strand=e.get("strand"),
                             polar_all=sum(x[1] in POLAR for x in allres) / len(allres)))
            print(f"{pdb} {a}-{b:3s} atom pairs {na:5d} residues {len(lab):3d} polar {rows[-1]['polar']:.2f} (whole complex {rows[-1]['polar_all']:.2f})")
def sp(x, y, R=rows):
    R = [r for r in R if r[x] is not None and r[y] is not None]; s = spearmanr([r[x] for r in R], [r[y] for r in R]); return round(float(s[0]), 2), round(float(s[1]), 3), len(R)
out = dict(rows=rows, size_vs_polar=sp("atom_pairs", "polar"), residues_vs_polar=sp("residues", "polar"), polar_vs_helix=sp("polar", "helix"), polar_vs_strand=sp("polar", "strand"), size_vs_helix=sp("atom_pairs", "helix"),
           small=float(np.mean([r["polar"] for r in rows if r["residues"] < 30])), large=float(np.mean([r["polar"] for r in rows if r["residues"] >= 30])), n_small=sum(r["residues"] < 30 for r in rows))
print({k: v for k, v in out.items() if k != "rows"}); json.dump(out, open(os.path.join(HERE, "polarity.json"), "w"), indent=1)
