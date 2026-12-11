# Protein Complex Jigsaw (PCJ)

**Exact counting and evidence-based weighting of protein complex assembly pathways.**

PCJ takes the evidence about a protein complex that you decide to accept (interfaces, binding dependencies,
competitions between partners, each with its source) and computes, exactly:

- which assembly pathways the evidence allows, under two assembly modes:
  nucleated (one subunit at a time joins the subcomplex that contains a nucleus; a pathway is a *binding order*) and
  modular (subcomplexes are built independently and joined in pairs; a pathway is an *assembly tree*);
- the support of any intermediate (the share of allowed pathways that pass through it) and, when the support
  is zero, the reason why the intermediate is excluded;
- how scores (interface size, abundance) change the probabilities of the allowed pathways, without removing any;
- what happens when a subunit or an interface is removed.

The same accepted model is drawn as printable jigsaw-like pieces with exercises and answer keys
(method → tool → education). For complexes too large for the exact calculation, `research/pcj_gfn/` contains
neural GFlowNets that were checked against the exact answers.

Counts are exact for the accepted model. They are not measured frequencies of assembly pathways in the cell.

## Quickstart

With the repository cloned and the package installed (next section), one command gives a complete answer on a bundled example:

```bash
pcjigsaw-analyse examples/analyse/eif3_interactions.csv --nucleus Prt1 --bottlenecks
```

For a complex of your own, either write one interface per row in a CSV file (`protein_a,protein_b`) or take the interfaces from a
structure file:

```bash
pcjigsaw-contacts 7ARC.cif --out interfaces.csv          # heavy-atom contacts within 5 A, one row an interface
pcjigsaw-analyse interfaces.csv --bottlenecks --json results.json
```

`--json` writes every number as JSON for a pipeline; without it the report is printed. `pcjigsaw-analyse --help` lists the
options, and the table below explains them.

## Install

```bash
python -m pip install -e .            # exact engine, command line, teaching material
python -m pip install -e ".[dev]"     # adds the test suite:  pytest -q
python -m pip install -e ".[dev,gfn]" # adds PyTorch, needed only by research/pcj_gfn
```

Or in a container, which needs nothing installed but Docker:

```bash
docker build -t pcjigsaw . && docker run --rm pcjigsaw
```

## Analyse your own complex

Write one interface per row in a CSV file (`protein_a,protein_b`), or extract the interfaces from structure files,
and run `pcjigsaw-analyse`:

```bash
pcjigsaw-analyse examples/analyse/eif3_interactions.csv --nucleus Prt1 --dependency "Tif34>Tif35" \
    --intermediate "Tif34+Tif35" --intermediate "Prt1+Tif34" --remove-each-interface
```

```text
Accepted model: 5 subunits, 4 interfaces, 0 independent loops, 1 binding dependencies, 0 competitions
Nucleated assembly from Prt1: 6 of 24 conceivable binding orders are allowed
Modular assembly: 14 assembly trees; 15 allowed subcomplexes
Intermediate Tif34 + Tif35
  nucleated: on 0 of 6 (support 0.000)
    excluded because it does not contain the nucleus Prt1; in nucleated assembly every intermediate contains the nucleus
  modular: on 5 of 14 (support 0.357)
...
```

| Option | Meaning |
|---|---|
| `--nucleus A` | subunit from which nucleated assembly starts |
| `--dependency "A>B"` | binding dependency: A must be bound before B (repeat as needed). `"A\|C>B"`: at least one of A, C must be bound before B, for copies of one protein or alternative partners |
| `--competition "A\|B"` | A and B cannot be in the same complex. `"A\|B\|C"`: at most one of them |
| `--intermediate "A+B+C"` | subcomplex whose support is wanted; an excluded one comes with the reason |
| `--module "A+B+C"` | (modular assembly, repeatable) a module known to assemble first: each module is built on its own and then joins as one unit; the report gives the share of all assembly trees that respect the modules, the last join and the first pairs of units |
| `--bottlenecks` | (modular assembly) three kinds of bottleneck: interfaces and subunits that every pathway needs; the best-supported subcomplex of each size and any obligatory intermediate; the last join |
| `--sensitivity` with `--intermediate`, and `--computational "A+B"` or `--evidence-column COL` | (modular assembly, at most 16 subunits) how far the supports, and the order of the first two intermediates, hold when interface scores are uncertain: experimental interfaces within a fraction gamma of their score, computational-only interfaces within a fraction rho |
| `--observed "A+B"` (repeat), with `--candidate other.csv` (repeat) | (modular assembly) the assembly score of the model against subcomplexes observed in experiments: for each one its support, how it compares with the other subcomplexes of its size, and the reason when the model does not allow it. No reference structure is needed. With `--candidate`, several interface tables of the same complex are ranked |
| `--same "A+C"` (repeat for each kind of identical subunit) | (modular assembly) for complexes with repeated subunits: the symmetries of the model, the number of assembly trees up to symmetry, and for each class of equivalent subcomplexes the support of one copy and of any copy, which is the value an experiment sees when it cannot tell the copies apart. `--interface-class-column` names the kinds of interface |
| `--suggest-same` (with `--proteins`) | proposes the groups for `--same`: copies of one protein whose interface patterns agree (Weisfeiler-Lehman description), and how far each group is from exact equivalence |
| `--compare other.csv` | compares two complexes: the Weisfeiler-Lehman distance (Chen et al. 2022) between their interface patterns, for complexes that need not have the same subunits (two species, two paralogous complexes); and, for two models of one complex, the interfaces that differ, the subunits whose surroundings change most and the intermediates whose exact support changes most |
| `--unavailable A` | subunit removed: what can still form, and which subunits can no longer be incorporated |
| `--remove-each-interface` | recompute with each interface removed in turn |
| `--score-column COL` | interface score (for example `atom_pairs` or `n_interface_res`) for the join weighting of the manuscript |
| `--join-weight time` (with `--score-column`) | early joins count more: the scores of the interfaces that a join closes are summed and divided by the time of the join (a subcomplex of k subunits is complete after k - 1 joins). Without it the join weighting of the manuscript is used |
| `--size-rule pairwise` or `subcomplex` (with `--score-column`) | the single assembly order that the size of the interfaces predicts (Levy et al. 2008; Marsh et al. 2013; Peterson et al. 2018), step by step, and beside each of its subcomplexes the share of all assembly trees that contain it. `pairwise` takes the interfaces in descending order of size; `subcomplex` joins at each step the two subcomplexes with the largest total interface between them. Sizes within `--size-tolerance` (default 0.02) count as equal |
| `--proteins FILE --abundance-column COL` | abundances for nucleated assembly (the next subunit is drawn in proportion to its abundance) |
| `--columns A B`, `--json` | other column names; machine-readable output |

From a structure of the complex (mmCIF or PDB format) to an analysis:

```bash
pcjigsaw-contacts 7ARC.cif --out interactions.csv       # 16 chains, 46 interfaces
pcjigsaw-analyse interactions.csv --score-column atom_pairs

pcjigsaw-contacts 7ARC.cif --out interactions.csv --buried-surface      # adds the surface each pair of chains buries
pcjigsaw-analyse interactions.csv --score-column buried_surface --size-rule subcomplex --join-weight time

pcjigsaw-contacts 7ARC.cif --out interactions.csv --descriptors         # buried surface, five descriptors, assembly_score, atom_pairs_12
pcjigsaw-analyse interactions.csv --score-column assembly_score --join-weight time --size-rule pairwise
```

`--descriptors` describes every interface by its buried surface, the shares of apolar, hot-spot (Trp, Tyr, Arg) and uncharged
residues among the residues in contact, the density of hydrogen bonds and the compactness of the less compact of its two chains,
and writes `assembly_score`: these descriptors combined, each weighted by how consistently it goes with early binding in 25
complexes of known assembly order (`research/pcj_gfn/heldout/importance_weighted_test.py`). With it, the most probable tree of
PCJ recovered 45 of 66 reported subcomplexes of those complexes against 40 with buried surface alone, each complex being scored
with weights from the others. On five further complexes read afterwards it was not better than buried surface (three tetramers that
every method solves, and one 24-chain urease), so treat it as a score to try beside buried surface, not as a replacement. The descriptors are tendencies that vary
between complexes: taken together they are associated with the order of assembly (p = 0.0006 by permutation,
`joint_descriptors_test.py`), but in the 20S proteasome of ten species the less compact alpha subunits assemble first, against the
negative weight that the score gives to the least compact chain (`proteasome_descriptors_test.py`).

`atom_pairs_12` is the number of pairs of heavy atoms of the two chains within 12 A: the same size as buried surface (rank
correlation 0.99) measured more smoothly, since it also counts the atoms behind those in contact. As the score, the most
probable tree of PCJ with `--join-weight time` recovered 38 of 52 reported subcomplexes of 21 complexes against 33 with buried
surface; other complexes were unchanged (`research/pcj_gfn/heldout/distance_test.py`).

`pcjigsaw-contacts` lists the pairs of chains in contact (heavy atoms within 5 Å; at least three residues in contact
on each chain, the rule of the manuscript). Give it the biological assembly when that differs from the asymmetric
unit; a file with several copies of the complex gives a disconnected network, which the analysis reports.
`pcjigsaw-extract` does the same for a folder of pairwise predicted models named `HUB__PARTNER.pdb`.

In Python:

```python
from pcjigsaw.analyse import Model, read_model, analyse
model = Model(["A", "B", "C"], [("A", "B"), ("B", "C"), ("A", "C")], dependencies=[("A", "C")])
result = analyse(model, nucleus="A", intermediates=[["B", "C"]])
```

The modular calculation is limited here to 22 subunits. The 16-chain peripheral arm of complex I
(PDB 7ARC; 1.2 × 10¹³ assembly trees) takes a few seconds; densely connected complexes of more than about 18
subunits take minutes. More examples are in `examples/analyse/README.md`.

## Other commands

```bash
pcjigsaw-render examples/vamp2/proteins.csv examples/vamp2/interactions.csv --out board.svg   # the model drawn as pieces
pcjigsaw-tiles  examples/vamp2/proteins.csv examples/vamp2/interactions.csv --out kit.pdf     # printable pieces, student and teacher sets
pcjigsaw-teach  vamp2 my_pack/        # worksheets and answer keys, every number computed exactly
pcjigsaw-variant vamp2 --label "syntaxin-1A not available" --unavailable Syntaxin-1A          # built-in models
pcjigsaw-count all                    # built-in models: VAMP2, NLRP3 inflammasome, 30S subunit
pcjigsaw-bench                        # how strongly binding dependencies reduce the number of binding orders
```

PCJ does not infer the molecular effect of a sequence variant: the user declares what the variant removes.
Failure of assembly is not treated as evidence of aggregation. An off-pathway state is reported only
when a documented rule for it is accepted (`pcjigsaw.misassembly`).

## Reproducing the manuscript

`REPRODUCIBILITY.md` and `RESULTS_INDEX.csv` list every reported result with its script, command and output.

```bash
python reproduce_all.py     # counts and supports for eIF3, VAMP2/SNARE and the proteasome
python verify_paper.py      # 167 numerical checks
python -m pytest -q
```

## Neural GFlowNets

`research/pcj_gfn/` contains the neural samplers of the manuscript, each compared with the exact answer on 7ARC:

- PCJ-GFN, which mirrors the exact recursion with a learned graph encoder (`neural/`);
- PCJ-WLGFN, in which the encoder is replaced by a fixed Weisfeiler-Lehman description of each subcomplex
  (`neural/`, `symmetry_gfn/`);
- a GFlowNet that proposes joins with a fixed backward policy, which recovers the exact log Z of 7ARC and was run on
  the complete 51-chain complex I (PDB 7ARD) (`joinflow/`).

They use interfaces only and are research code for the networks analysed, not a general command.
`research/pcj_gfn/heldout/` holds the tests on deposited structures: ten complexes with intermediates reported from
experiment, and the Weisfeiler-Lehman distance for one complex in several species. It also holds the comparison with existing
methods of predicting the assembly order (the size rule and Path-LZerD) on 21 complexes of three to seven chains and on four
further complexes, and on RNA polymerase II and the 20S proteasome; the complete complex I under the size rule is in
`research/pcj_gfn/joinflow/`. `research/hgtflow/` is the earlier
prototype.

## The browser view

A model can also be explored in a web page that needs no server and no installation:

    python sj_visual.py eif3        # writes jigsaw_eif3.html; also: vamp2, proteasome
    open jigsaw_eif3.html           # or double-click the file

The page shows the allowed binding orders (nucleated assembly) or assembly trees (modular assembly), gives the support
of a chosen subcomplex and the reason when it cannot form, and shows what removing one interface or binding
dependency changes. `jigsaw_eif3.html` and `jigsaw_vamp2.html` are included. The page uses the same terms as the
article and as `pcjigsaw-analyse`. For VAMP2 the modular view shows the interface-only model (5,412 assembly trees,
Supplementary Table S2), as stated on the page; `pcjigsaw-analyse` gives the models with binding dependencies.

## What is where

```
src/pcjigsaw/            the package: the exact engine, the command line, the contact extraction
src/scijigsaw/           the earlier package name, kept for the commands that were published under it
                         (pcjigsaw-count, -bench, -extract, -render, -tiles); the engine itself is in pcjigsaw
tests/                   the test suite (pytest -q)
examples/                interface tables, structures and small scripts that use the package
education/               the printable pieces, exercises and answer keys
research/pcj_gfn/        the neural GFlowNets, their runs and their results
benchmark/, analysis/    the data and scripts of the comparisons in the article
docs/release_notes/      the notes of every release
legacy/                  files kept for the record, not part of the tool
sj_visual.py             the browser view (python sj_visual.py eif3 writes jigsaw_eif3.html)
sj_prob.py, sj_navigate.py, sj_session.py, sj_cryoem.py
                         modules of the first version, still used by the browser view and the examples
run_*.py, eif3_*.py, make_figure2_lambda.py, scijigsaw_gtex_weighting.py, jigsaw_rapamycin_frb_demo.py
                         the one-off scripts of the case studies, each writing the numbers of one section
reproduce_all.py         runs the case studies in order
verify_paper.py          checks every number of the article against the code (167 checks)
```

## Terms used in earlier versions

Earlier releases and some older scripts use other terms: *seed* or *seed-anchored* for
nucleus and nucleated assembly, *merger* for modular assembly, *contact* for interface, *prerequisite* for binding
dependency, *exclusion* for competition. The package was first distributed as `scijigsaw`; that import name and the
`scijigsaw-*` commands still work.

## Citation and licence

Please cite the manuscript and the version of the software you used; see `CITATION.cff`.
*Protein Complex Jigsaw: exact counting and evidence-based weighting of protein complex assembly pathways*
(Liò and Liò). Repository: https://github.com/219plgit/protein-complex-jigsaw. MIT licence, see `LICENSE`.
