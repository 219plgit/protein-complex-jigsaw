"""Compares co-folding predictions of the subcomplexes of cofold_jobs.csv with their exact support and with experiment.

Results are read in one of three ways (job names as written by cofold_inputs.py):
  --table FILE.csv     columns: job (or complex and subcomplex), iptm; optional: ptm, ranking_score
  --af3 DIR            folders of the AlphaFold Server or AlphaFold 3, searched for *<job>*summary_confidences_0.json (iptm, ptm,
                       ranking_score, chain_pair_iptm)
  --boltz DIR          Boltz output, searched for confidence_<job>_model_0.json (iptm, ptm, confidence_score)
Read-outs, on the predictions found:
(1) Spearman correlation of the interface confidence (ipTM) with the exact support of the subcomplex: over all, for pairs and
    for larger subcomplexes, and within each complex (median and signs);
(2) subcomplexes reported from experiment against the others: median ipTM, and the probability that a reported one has the higher
    ipTM (area under the curve; Mann-Whitney test); the same for the exact support, for comparison;
(3) for pairs: ipTM against buried surface;
(4) with --af3: a pair predicted alone against the same pair inside a predicted triple (chain_pair_iptm): a rise marks an
    interface that depends on the third chain.

  python3 cofold_compare.py --table results.csv   ->  cofold_compare.json, cofold_compare.txt"""
import os, sys, json, csv, glob, argparse, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from cofold_inputs import job_name
from scipy.stats import spearmanr, mannwhitneyu
def read(a):
    R = {}
    if a.table:
        for r in csv.DictReader(open(a.table)):
            j = r.get("job") or job_name(r["complex"], r["subcomplex"]); R[j.lower()] = {k: float(v) for k, v in r.items() if k in ("iptm", "ptm", "ranking_score") and v not in ("", None)}
    for d, pat, key in ((a.af3, "*summary_confidences_0.json", None), (a.boltz, "confidence_*_model_0.json", None)):
        if not d: continue
        for f in glob.glob(os.path.join(d, "**", pat), recursive=True):
            x = json.load(open(f)); R[os.path.basename(f).lower()] = dict(iptm=x.get("iptm"), ptm=x.get("ptm"), ranking_score=x.get("ranking_score", x.get("confidence_score")), chain_pair_iptm=x.get("chain_pair_iptm"))
    return R
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table"); ap.add_argument("--af3"); ap.add_argument("--boltz"); ap.add_argument("--out", default=os.path.join(HERE, "cofold_compare")); a = ap.parse_args()
    jobs = list(csv.DictReader(open(os.path.join(HERE, "cofold_jobs.csv")))); R = read(a); L = []; out = lambda s: (L.append(s), print(s))[0]; res = {}; rows = []
    for j in jobs:
        n = job_name(j["complex"], j["subcomplex"]); hit = R.get(n) or next((v for k, v in R.items() if n + "_summary" in k or "_" + n + "_" in k or k == "confidence_" + n + "_model_0.json"), None)
        if hit and hit.get("iptm") is not None: rows.append(dict(j, job=n, iptm=float(hit["iptm"]), support=float(j["exact_support"]), reported=j["reported_from_experiment"] == "yes", size=int(j["size"]), cp=hit.get("chain_pair_iptm")))
    out(f"{len(rows)} of {len(jobs)} subcomplexes have a prediction"); res["found"] = len(rows)
    if len(rows) < 6: out("too few predictions for the comparisons"); sys.exit()
    def corr(sel, label):
        v = [r for r in rows if sel(r)]
        if len(v) < 5: return
        c, p = spearmanr([r["support"] for r in v], [r["iptm"] for r in v]); res.setdefault("support against ipTM", {})[label] = dict(n=len(v), spearman=float(c), p=float(p)); out(f"    {label:28s} n = {len(v):3d}   Spearman {c:+.2f}   p = {p:.3g}")
    out("(1) exact support against ipTM"); corr(lambda r: True, "all"); corr(lambda r: r["size"] == 2, "pairs"); corr(lambda r: r["size"] > 2, "larger subcomplexes"); w = []
    for cx in sorted({r["complex"] for r in rows}):
        v = [r for r in rows if r["complex"] == cx]
        if len(v) >= 4 and len({r["iptm"] for r in v}) > 1 and len({r["support"] for r in v}) > 1: w.append(float(spearmanr([r["support"] for r in v], [r["iptm"] for r in v])[0]))
    if w: res["within complexes"] = dict(complexes=len(w), median=st.median(w), positive=sum(x > 0 for x in w), negative=sum(x < 0 for x in w)); out(f"    within complexes ({len(w)}): median {st.median(w):+.2f}; positive in {sum(x > 0 for x in w)}, negative in {sum(x < 0 for x in w)}")
    yes = [r for r in rows if r["reported"]]; no = [r for r in rows if not r["reported"]]; out(f"(2) reported from experiment ({len(yes)}) against the others ({len(no)})"); res["reported"] = {}
    if len(yes) >= 3 and len(no) >= 3:
        for k in ("iptm", "support"):
            u, p = mannwhitneyu([r[k] for r in yes], [r[k] for r in no], alternative="two-sided"); auc = u / (len(yes) * len(no)); res["reported"][k] = dict(median_reported=st.median(r[k] for r in yes), median_others=st.median(r[k] for r in no), auc=float(auc), p=float(p))
            out(f"    {k:8s} median {st.median(r[k] for r in yes):.3f} against {st.median(r[k] for r in no):.3f};  a reported one is higher with probability {auc:.2f} (p = {p:.3g})")
    pr = [r for r in rows if r["size"] == 2 and r["buried_surface_A2"] not in ("", None)]
    if len(pr) >= 5: c, p = spearmanr([float(r["buried_surface_A2"]) for r in pr], [r["iptm"] for r in pr]); res["pairs, buried surface against ipTM"] = dict(n=len(pr), spearman=float(c), p=float(p)); out(f"(3) pairs: buried surface against ipTM: n = {len(pr)}, Spearman {c:+.2f} (p = {p:.3g})")
    ch = []
    for t in rows:
        if t["size"] != 3 or not t["cp"]: continue
        tc = t["subcomplex"].split("+")
        for i in range(3):
            for k in range(i + 1, 3):
                pair = next((r for r in rows if r["complex"] == t["complex"] and r["size"] == 2 and set(r["subcomplex"].split("+")) == {tc[i], tc[k]}), None)
                if pair: ch.append(dict(complex=t["complex"], pair=pair["subcomplex"], third=[c for c in tc if c not in (tc[i], tc[k])][0], alone=pair["iptm"], in_triple=float(t["cp"][i][k])))
    if ch:
        res["pair alone against pair in a triple"] = ch; out(f"(4) {len(ch)} pairs predicted alone and inside a triple: median change of the pair ipTM {st.median(c['in_triple'] - c['alone'] for c in ch):+.3f}; rises of more than 0.2:")
        for c in sorted(ch, key=lambda c: c["alone"] - c["in_triple"])[:10]:
            if c["in_triple"] - c["alone"] > 0.2: out(f"    {c['complex']} {c['pair']} with {c['third']}: {c['alone']:.2f} -> {c['in_triple']:.2f}")
    json.dump(res, open(a.out + ".json", "w"), indent=1); open(a.out + ".txt", "w").write("\n".join(L) + "\n")
