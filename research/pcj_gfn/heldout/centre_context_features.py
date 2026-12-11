"""Where in an interface the bonding lies, and how much an interface shares with a third chain.  For centre_context_test.py.
The 25 complexes with reported subcomplexes; heavy atoms of protein residues.

For each interface (contacts = atom pairs within 4.5 A; r = distance of the midpoint of a contact from the centre of the contacts,
measured in the least-squares plane of the interface; R = root mean square of r over the contacts):
  r_hbonds, r_carbon, r_polar_carbon   mean r of the hydrogen bonds (N/O with N/O within 3.5 A), of the carbon-carbon contacts and of the
                    contacts of one polar and one carbon atom, each over the mean r of all contacts (below 1 = nearer the centre);
  central_share     share of the contacts with r < R (0.5 for contacts spread evenly over a disc);
  residue_centre    Spearman correlation, over the residues in contact, between the contacts a residue makes and its r
                    (negative = the residues that make most contacts are central);
  r_hot_spot, r_apolar_res, r_charged_res   mean r of Trp/Tyr/Arg, of apolar and of charged residues over the mean r of all residues;
  shared_fraction   share of the residues of the interface (both chains) that are also in contact with a third chain.
For each connected triple of chains: buried_three = S(A) + S(B) + S(C) - S(ABC) and pair_sum = the summed buried surface of its
pairs; (buried_three - pair_sum) / pair_sum is the part of the burial that the pairs do not add up to.
  python3 centre_context_features.py STRUCTURES_DIR   ->  centre_context_features.json"""
import sys, os, json, warnings, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src")); warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from pcjigsaw.contacts import _surface
APOLAR = set("ALA VAL LEU ILE MET PHE TRP PRO GLY CYS".split()); CHARGED = set("ASP GLU LYS ARG".split()); HOT = set("TRP TYR ARG".split())
if __name__ == "__main__":
    sdir = sys.argv[1]; op = os.path.join(HERE, "centre_context_features.json"); out = json.load(open(op)) if os.path.exists(op) else {}; jobs = {}
    for src in ("bsa_tables.json", "independent_networks.json"):
        for pdb, d in json.load(open(os.path.join(HERE, src))).items(): jobs[pdb] = (d["file"], list(d["chains"]), [(e["a"], e["b"], e["buried_surface"]) for e in d["interfaces"]])
    for pdb, (f, chains, E) in jobs.items():
        if pdb in out: continue
        model = next(iter(MMCIFParser(QUIET=True).get_structure("s", os.path.join(sdir, f)))); A = {}
        for c in chains:
            at = [(x.coord, (x.element or "").upper(), i, r.get_resname()) for i, r in enumerate(model[c]) if r.id[0] == " " for x in r if (x.element or "").upper() not in ("H", "D")]
            A[c] = (np.array([q[0] for q in at], float), np.array([q[1] for q in at]), np.array([q[2] for q in at]), {q[2]: q[3] for q in at})
        touch = {c: {} for c in chains}; rows = []; pend = []
        for a, b, s in E:
            Xa, Ea, Ra, Na = A[a]; Xb, Eb, Rb, Nb = A[b]; pr = cKDTree(Xa).query_ball_tree(cKDTree(Xb), 4.5); I = np.array([i for i, js in enumerate(pr) for _ in js], int); J = np.array([j for js in pr for j in js], int)
            if len(I) < 10: rows.append(dict(a=a, b=b, contacts=int(len(I)))); touch[a][b] = set(Ra[I].tolist()) if len(I) else set(); touch[b][a] = set(Rb[J].tolist()) if len(J) else set(); continue
            d = np.linalg.norm(Xa[I] - Xb[J], axis=1); mid = (Xa[I] + Xb[J]) / 2; cen = mid.mean(0); nrm = np.linalg.svd(mid - cen)[2][2]; v = mid - cen; v = v - np.outer(v @ nrm, nrm); r = np.linalg.norm(v, axis=1); R = float(np.sqrt((r ** 2).mean()))
            pa = np.isin(Ea[I], ("N", "O")); pb = np.isin(Eb[J], ("N", "O")); hb = pa & pb & (d <= 3.5); cc = (Ea[I] == "C") & (Eb[J] == "C"); pc = pa ^ pb; mr = float(r.mean()); rel = lambda m: float(r[m].mean() / mr) if m.sum() >= 3 else None
            res = {}                                                     # residue -> (contacts, sum of r, name)
            for side, RR, II, NN in (("a", Ra, I, Na), ("b", Rb, J, Nb)):
                for k, ri in zip(RR[II], r):
                    q = res.setdefault((side, int(k)), [0, 0.0, NN[int(k)]]); q[0] += 1; q[1] += ri
            cnt = np.array([q[0] for q in res.values()]); rr = np.array([q[1] / q[0] for q in res.values()]); nm = [q[2] for q in res.values()]; mrr = float(rr.mean()); relr = lambda S_: float(rr[[n in S_ for n in nm]].mean() / mrr) if sum(n in S_ for n in nm) >= 2 else None
            rc = float(spearmanr(cnt, rr)[0]) if len(cnt) >= 5 and np.ptp(cnt) > 0 else None
            touch[a][b] = set(Ra[I].tolist()); touch[b][a] = set(Rb[J].tolist())
            rows.append(dict(a=a, b=b, contacts=int(len(I)), r_hbonds=rel(hb), r_carbon=rel(cc), r_polar_carbon=rel(pc), central_share=float((r < R).mean()), residue_centre=rc, r_hot_spot=relr(HOT), r_apolar_res=relr(APOLAR), r_charged_res=relr(CHARGED)))
        for x in rows:
            a, b = x["a"], x["b"]; ra, rb = touch[a].get(b, set()), touch[b].get(a, set()); oa = set().union(*[v for k, v in touch[a].items() if k != b]) if len(touch[a]) > 1 else set(); ob = set().union(*[v for k, v in touch[b].items() if k != a]) if len(touch[b]) > 1 else set()
            x["shared_fraction"] = (len(ra & oa) + len(rb & ob)) / max(1, len(ra) + len(rb))
        bs = {frozenset((a, b)): s for a, b, s in E}; by = {c.id: c for c in model}; alone = {c: _surface([by[c]]) for c in chains}; tri = []
        for t in itertools.combinations(chains, 3):
            ps = [bs[frozenset(p)] for p in itertools.combinations(t, 2) if frozenset(p) in bs]
            if len(ps) < 2 or len(tri) >= 60: continue
            b3 = sum(alone[c] for c in t) - _surface([by[c] for c in t]); tri.append(dict(chains=list(t), pairs=len(ps), buried_three=round(b3, 1), pair_sum=round(sum(ps), 1)))
        out[pdb] = dict(interfaces=rows, triples=tri); json.dump(out, open(op, "w")); print(pdb, len(rows), "interfaces", len(tri), "triples", flush=True)
