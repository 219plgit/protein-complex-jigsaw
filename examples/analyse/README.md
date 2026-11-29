# Analysing your own complex

`pcjigsaw-analyse` takes a table of interfaces (one pair of subunits per row) and, optionally, binding
dependencies and competitions. It returns the allowed binding orders (nucleated assembly), the assembly trees
(modular assembly), the support of any intermediate and the reason when an intermediate is excluded.

    # yeast eIF3 core: 6 of 24 binding orders from Prt1, 14 assembly trees;
    # the Tif34-Tif35 dimer is on 5 of 14 trees and on no binding order from Prt1
    pcjigsaw-analyse examples/analyse/eif3_interactions.csv --nucleus Prt1 --dependency "Tif34>Tif35" \
        --intermediate "Tif34+Tif35" --intermediate "Prt1+Tif34" --remove-each-interface

    # the fusion machinery around VAMP2 (seating model): 252 of 5,040 binding orders, 536 trees
    D='--dependency VAMP2>SNAP25 --dependency VAMP2>Syntaxin-1A --dependency SNAP25>Syntaxin-1A
       --dependency Syntaxin-1A>Munc18-1 --dependency VAMP2>Complexin --dependency Syntaxin-1A>Complexin
       --dependency SNAP25>Syt-1 --dependency Syntaxin-1A>Syt-1 --dependency VAMP2>Synaptophysin --dependency VAMP2>SNCA'
    pcjigsaw-analyse examples/analyse/vamp2_interactions.csv --nucleus VAMP2 $D
    pcjigsaw-analyse examples/analyse/vamp2_interactions.csv --nucleus VAMP2 $D --unavailable Syntaxin-1A

    # from a structure of the complex (mmCIF or PDB): list the interfaces between chains, then analyse them
    pcjigsaw-contacts 7ARC.cif --out interactions.csv
    pcjigsaw-analyse interactions.csv --score-column atom_pairs

    # the 16-chain peripheral arm of complex I (PDB 7ARC): 1.2e13 trees, log Z = 30.9458 (about a minute)
    pcjigsaw-analyse research/results/7arc_contacts_annotated.csv --columns chain_a chain_b --score-column atom_pairs

Options: `--dependency "A>B"` (A must be bound before B), `--competition "A|B"` (A and B cannot be in the same
complex), `--intermediate "A+B+C"`, `--module "A+B+C"` (modules that assemble first and then join as units; modular assembly only), `--unavailable A`, `--remove-each-interface`, `--bottlenecks` (what every pathway needs, the best-supported subcomplex of each size, the last join), `--score-column`, `--proteins`
with `--abundance-column`, `--json`. In Python: `from pcjigsaw.analyse import read_model, analyse`.

The modular calculation is exact and is limited here to 22 subunits; densely connected complexes of more than
about 18 subunits take minutes. Counts are exact for the accepted model; they are not measured frequencies of
assembly pathways in the cell.

## Two sources of evidence: `--sensitivity`

`eif3_af3_interactions.csv` holds the seven interfaces of the eIF3 core found in all ten AlphaFold 3 predictions, with their
size and a column `evidence` (four are also in the experimental network, three are computational only).

```
pcjigsaw-analyse eif3_af3_interactions.csv --score-column interface_residues --dependency "Tif34>Tif35" \
    --intermediate Tif34+Tif35 --intermediate Prt1+Tif34 --sensitivity --evidence-column evidence
```

Every experimental interface may have any score within a fraction gamma of its declared score, every computational-only
interface within a fraction rho. For each pair (rho, gamma) from 0 to 1 the report gives the lowest and highest support of
each intermediate, and the largest gamma up to which the first intermediate stays better supported than the second for every
score in the range. `--json` gives the full grid; `python plot_sensitivity.py result.json figure.pdf` draws it.

The option is for complexes of at most 16 subunits. The exact calculation is repeated many times in a fast form (the possible
joins are listed once). With at most ten interfaces every extreme combination of scores is tried; with more, the search starts
from the combination chosen one score at a time and from 32 combinations drawn at random. Both are followed by a refinement
inside the range, so the bounds are searched, not proven. Guide to the time needed with two intermediates: seconds for 5
subunits, about a minute for 10 and ten minutes for 12 on the default grid, and about 40 minutes for the 16 chains of 7ARC
with a single source of evidence. `--sensitivity-steps 3` gives a coarser and faster grid.
