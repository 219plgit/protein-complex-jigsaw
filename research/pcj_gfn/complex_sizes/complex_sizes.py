"""Sizes of the curated human complexes of the Complex Portal (ComplexTAB file 9606.tsv).
Participants: the expanded participant list (subcomplexes replaced by their members).  Proteins: UniProt accessions (isoforms and
processed chains included; a set of alternative proteins in brackets is one participant); small molecules (CHEBI), RNA (URS) and other identifiers are left out.  Chains = sum of the stoichiometries;
a stoichiometry of 0 (not known) counts as one chain.
The file is not kept here: https://www.ebi.ac.uk/complexportal/download (ComplexTAB, Homo sapiens; read on 8 December 2026, 2,533 complexes).
  python3 complex_sizes.py 9606.tsv   ->  complex_sizes.json"""
import csv, sys, re, json, os
csv.field_size_limit(10**9)
rows = list(csv.reader(open(sys.argv[1], encoding="utf-8"), delimiter="\t")); h, rows = rows[0], rows[1:]
up = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+|-PRO_\d+)?$")
out = []; other = {}; unknown = 0
for r in rows:
    prot = {}; unk = False
    for item in r[18].split("|"):
        m = re.match(r"^(.*)\((\d+)\)$", item.strip())
        if not m: continue
        ident, n = m.group(1), int(m.group(2))
        if ident.startswith("[") and all(up.match(q.strip()) for q in ident.strip("[]").split(",")): ident = ident.strip("[]").split(",")[0].strip() + "*"     # one of several alternative proteins: one participant
        if up.match(ident.rstrip("*")):
            if n == 0: unk = True; n = 1
            prot[ident] = prot.get(ident, 0) + n
        else: k = ident.split(":")[0].split("_")[0][:6]; other[k] = other.get(k, 0) + 1
    if prot: out.append(dict(ac=r[0], name=r[1], proteins=len(prot), chains=sum(prot.values()), stoichiometry_unknown=unk)); unknown += unk
n = len(out); res = dict(complexes=n, with_a_stoichiometry_not_known=unknown, other_participants=other)
for key in ("proteins", "chains"):
    v = sorted(x[key] for x in out); res[key] = dict(median=v[n // 2], mean=round(sum(v) / n, 2), largest=v[-1],
        share={f"more than {t}": round(sum(1 for x in v if x > t) / n, 4) for t in (4, 7, 12, 16, 20, 50)}, count={f"more than {t}": sum(1 for x in v if x > t) for t in (4, 7, 12, 16, 20, 50)})
res["largest_by_chains"] = [(x["name"], x["chains"], x["proteins"]) for x in sorted(out, key=lambda x: -x["chains"])[:12]]
big = [x for x in out if x["chains"] > 20]
res["more_than_20_chains"] = dict(entries=len(big), proteasome_forms=sum("proteasome" in x["name"].lower() for x in big), spliceosome_states=sum("spliceosom" in x["name"].lower() for x in big),
                                  names=sorted((x["name"], x["chains"], x["proteins"]) for x in big))
kn = [x for x in out if not x["stoichiometry_unknown"]]; v = sorted(x["chains"] for x in kn)
res["chains_where_all_stoichiometries_are_known"] = dict(complexes=len(kn), median=v[len(v) // 2], share={f"more than {t}": round(sum(1 for x in v if x > t) / len(v), 4) for t in (7, 12, 20)})
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "complex_sizes.json"), "w"), indent=1); print(json.dumps(res, indent=1))
