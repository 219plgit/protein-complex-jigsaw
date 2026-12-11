"""Input files for the co-folding predictions of cofold_jobs.csv, in three formats.

Sequences: the full sequence of each chain as deposited (_entity_poly of the mmCIF entry), kept in cofold_sequences.json so that the
inputs can be written again without the structure files.
  python3 cofold_inputs.py STRUCTURES_DIR OUT_DIR     the first time (reads the sequences);  python3 cofold_inputs.py [OUT_DIR]  afterwards
writes into OUT_DIR:
  af3_server_jobs.json      the batch format of the AlphaFold Server (a list of jobs; upload under "Upload JSON")
  colabfold/<job>.fasta     one file a job for ColabFold / AlphaFold-Multimer (chains joined by ":")
  boltz/<job>.yaml          one file a job for Boltz
  jobs.csv                  job name, complex, subcomplex, chains, total residues
A job is named <complex>_<chains>, lower case, with "+" and "-" written as "_" and "m" (1s5b_d_h; 3vyt_c_cm2).  cofold_compare.py
reads the results by these names."""
import os, sys, json, csv
HERE = os.path.dirname(os.path.abspath(__file__))
def job_name(cx, sub): return (cx + "_" + sub.replace("+", "_").replace("-", "m")).lower()
if __name__ == "__main__":
    sp = os.path.join(HERE, "cofold_sequences.json"); seqs = json.load(open(sp)) if os.path.exists(sp) else {}; jobs = list(csv.DictReader(open(os.path.join(HERE, "cofold_jobs.csv"))))
    args = sys.argv[1:]; sdir = args[0] if len(args) == 2 or (len(args) == 1 and not os.path.exists(sp)) else None; odir = args[1] if len(args) == 2 else (args[0] if len(args) == 1 and not sdir else os.path.join(HERE, "cofold_inputs"))
    if sdir:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        files = {**{p: d["file"] for p, d in json.load(open(os.path.join(HERE, "bsa_tables.json"))).items()}, **{p: d["file"] for p, d in json.load(open(os.path.join(HERE, "independent_networks.json"))).items()}}
        for cx in sorted({j["complex"] for j in jobs}):
            m = MMCIF2Dict(os.path.join(sdir, files[cx])); L = lambda k: m[k] if isinstance(m[k], list) else [m[k]]; seqs[cx] = {}
            for strands, s in zip(L("_entity_poly.pdbx_strand_id"), L("_entity_poly.pdbx_seq_one_letter_code_can")):
                for c in strands.split(","): seqs[cx][c.strip()] = s.replace("\n", "").replace(" ", "")
        json.dump(seqs, open(sp, "w"), indent=1)
    os.makedirs(os.path.join(odir, "colabfold"), exist_ok=True); os.makedirs(os.path.join(odir, "boltz"), exist_ok=True); af3 = []; rows = []
    for j in jobs:
        cx = j["complex"]; chains = j["subcomplex"].split("+"); name = job_name(cx, j["subcomplex"]); sq = [seqs[cx][c] for c in chains]; uniq = {}
        for s in sq: uniq[s] = uniq.get(s, 0) + 1
        af3.append(dict(name=name, modelSeeds=[], sequences=[dict(proteinChain=dict(sequence=s, count=n)) for s, n in uniq.items()], dialect="alphafoldserver", version=1))
        open(os.path.join(odir, "colabfold", name + ".fasta"), "w").write(">" + name + "\n" + ":".join(sq) + "\n")
        ids = "ABCDEFGH"; y = "version: 1\nsequences:\n"; k = 0
        for s, n in uniq.items(): y += "  - protein:\n      id: [" + ", ".join(ids[k + q] for q in range(n)) + "]\n      sequence: " + s + "\n"; k += n
        open(os.path.join(odir, "boltz", name + ".yaml"), "w").write(y); rows.append(dict(job=name, complex=cx, subcomplex=j["subcomplex"], chains=len(chains), residues=sum(len(s) for s in sq)))
    json.dump(af3, open(os.path.join(odir, "af3_server_jobs.json"), "w"), indent=1)
    with open(os.path.join(odir, "jobs.csv"), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "jobs written to", odir, "; residues per job from", min(r["residues"] for r in rows), "to", max(r["residues"] for r in rows), "; total", sum(r["residues"] for r in rows))
