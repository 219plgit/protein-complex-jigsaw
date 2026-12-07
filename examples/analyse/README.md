# Analysing your own complex

`pcjigsaw-analyse` takes a table of interfaces (one pair of subunits per row) and, optionally, binding
dependencies and competitions. It returns the allowed binding orders (nucleated assembly), the assembly trees
(modular assembly), the support of any intermediate and the reason when an intermediate is excluded.

    # yeast eIF3 core: 6 of 24 binding orders from Prt1, 14 assembly trees;
    # the Tif34-Tif35 dimer is on 5 of 14 trees and on no binding order from Prt1
    pcjigsaw-analyse examples/analyse/eif3_interactions.csv --nucleus Prt1 --dependency "Tif34>Tif35" \
        --intermediate "Tif34+Tif35" --intermediate "Prt1+Tif34" --remove-each-interface

    # the fusion machinery around VAMP2 (seating model): 252 of 5,040 binding orders, 536 trees
    D='--dependency SNAP25>Syntaxin-1A --dependency Syntaxin-1A>Munc18-1 --dependency VAMP2>Complexin
       --dependency Syntaxin-1A>Complexin --dependency SNAP25>Syt-1 --dependency Syntaxin-1A>Syt-1'
    pcjigsaw-analyse examples/analyse/vamp2_interactions.csv --nucleus VAMP2 $D
    pcjigsaw-analyse examples/analyse/vamp2_interactions.csv --nucleus VAMP2 $D --unavailable Syntaxin-1A

    # from a structure of the complex (mmCIF or PDB): list the interfaces between chains, then analyse them
    # (download the structure first, for example https://files.rcsb.org/download/7ARC.cif)
    pcjigsaw-contacts 7ARC.cif --out interactions.csv
    pcjigsaw-analyse interactions.csv --score-column atom_pairs

    # the 16-chain peripheral arm of complex I (PDB 7ARC): 1.2e13 trees, log Z = 30.9458 (a few seconds)
    pcjigsaw-analyse research/results/7arc_contacts_annotated.csv --columns chain_a chain_b --score-column atom_pairs

Options: `--dependency "A>B"` (A must be bound before B), `--competition "A|B"` (A and B cannot be in the same
complex), `--intermediate "A+B+C"`, `--module "A+B+C"` (modules that assemble first and then join as units; modular assembly only), `--unavailable A`, `--remove-each-interface`, `--bottlenecks` (what every pathway needs, the best-supported subcomplex of each size, the last join), `--observed "A+B"` with `--candidate other.csv` (assembly score, below), `--same "A+C"` (repeated subunits and symmetry, below), `--score-column`, `--proteins`
with `--abundance-column`, `--json`. In Python: `from pcjigsaw.analyse import read_model, analyse`.

The modular calculation is exact and is limited here to 22 subunits; densely connected complexes of more than
about 18 subunits take minutes. Counts are exact for the accepted model; they are not measured frequencies of
assembly pathways in the cell.

## Two sources of evidence: `--sensitivity`

`eif3_af3_interactions.csv` holds the seven interfaces of the eIF3 core found in all ten AlphaFold 3 predictions, with their
size and a column `evidence` (four are also in the experimental network, three are computational only).

```
pcjigsaw-analyse examples/analyse/eif3_af3_interactions.csv --score-column interface_residues --dependency "Tif34>Tif35" \
    --intermediate Tif34+Tif35 --intermediate Prt1+Tif34 --sensitivity --evidence-column evidence
```

Every experimental interface may have any score within a fraction gamma of its declared score, every computational-only
interface within a fraction rho. For each pair (rho, gamma) from 0 to 1 the report gives the lowest and highest support of
each intermediate, and the largest gamma up to which the first intermediate stays better supported than the second for every
score in the range. `--json` gives the full grid; `python examples/analyse/plot_sensitivity.py result.json figure.pdf` draws it.

The option is for complexes of at most 16 subunits. The exact calculation is repeated many times in a fast form (the possible
joins are listed once). With at most ten interfaces every extreme combination of scores is tried; with more, the search starts
from the combination chosen one score at a time and from 32 combinations drawn at random. Both are followed by a refinement
inside the range; the bounds are obtained by search. Guide to the time needed with two intermediates: seconds for 5
subunits, about a minute for 10 and ten minutes for 12 on the default grid, and about 40 minutes for the 16 chains of 7ARC
with a single source of evidence. `--sensitivity-steps 3` gives a coarser and faster grid.

## Scoring a predicted complex against observed subcomplexes: `--observed`

A predicted complex should be able to build the subcomplexes that experiments have seen. The assembly score measures this
from the interfaces of the model alone; no reference structure is needed.

```
pcjigsaw-analyse examples/analyse/eif3_af3_interactions.csv --dependency "Tif34>Tif35" \
    --observed Tif34+Tif35 --observed Prt1+Tif34 --observed Prt1+Tif34+Tif35 \
    --candidate examples/analyse/eif3_interactions.csv --candidate examples/analyse/eif3_candidate_misplaced.csv
```

```
Assembly score against 3 observed subcomplexes: 0.933  (3 of 3 allowed by the model)
  [Tif34 + Tif35]: support 0.444, at least as high as 100% of the 5 subcomplexes of 2 subunits
  [Prt1 + Tif34]: support 0.296, at least as high as 80% of the 5 subcomplexes of 2 subunits
  [Prt1 + Tif34 + Tif35]: support 0.222, at least as high as 100% of the 5 subcomplexes of 3 subunits
Candidate models ranked by assembly score:
   1  1.000  3/3 allowed  examples/analyse/eif3_interactions.csv  (4 interfaces, 14 trees)
   2  0.933  3/3 allowed  examples/analyse/eif3_af3_interactions.csv  (7 interfaces, 27 trees)
   3  0.500  2/3 allowed  examples/analyse/eif3_candidate_misplaced.csv  (7 interfaces, 15 trees)  not allowed: [Tif34 + Tif35]
```

Each observed subcomplex receives the share of the subcomplexes of the same size whose exact support is not higher than its
own, and 0 when the model does not allow it; the score is the mean. It is 1 when every observed subcomplex is the best
supported of its size and 0 when none can form. For a subcomplex that is not allowed, the report gives the reason (here: no
interface connects Tif34 to Tif35 in the third table, where that interface was moved on purpose).

`--candidate` (repeat) ranks further interface tables of the same complex with the same options; `--proteins` fixes the list
of subunits when the tables differ. With `--score-column` the supports are the weighted ones. The calculation is the exact
modular one (at most 22 subunits; seconds for the 16 chains of 7ARC). In Python:
`from pcjigsaw.analyse import assembly_score, rank_candidates`.

The score responds to interfaces that are misplaced or missing. On 353 candidate networks of the peripheral arm of complex I
it followed the share of native interfaces (Spearman 0.87; `research/pcj_gfn/assembly_score/`). Surplus interfaces leave the
observed subcomplexes allowed, so interface scores such as DockQ complement it.

## Complexes with repeated subunits: `--same`

Many complexes contain several copies of the same subunit. Their assembly pathways then come in groups that differ only in
which copy is used, and an experiment usually cannot tell the copies apart. `--same` names the identical subunits; the command
finds the symmetries of the model and reports the pathways up to symmetry and the support of classes of equivalent subcomplexes.

```
pcjigsaw-analyse examples/analyse/haemoglobin_2qsp_interfaces.csv --same A+C --same B+D --score-column atom_pairs
```

```
Symmetry: 2 symmetries of the model (the identity included), equivalent subunits: A = C; B = D
    A→C, B→D, C→A, D→B
  assembly trees: 15; up to symmetry: 9  (reduction 1.67-fold)
  classes of equivalent subcomplexes (any copy = share of trees with at least one copy, the value an experiment sees):
    [A + B]: 2 copies  (A+B, C+D): one copy 0.200, any copy 0.333; with scores 0.254 and 0.399
    [A + C]: 1 copy: one copy 0.200, any copy 0.200; with scores 0.131 and 0.131
    [A + D]: 2 copies  (B+C, A+D): one copy 0.200, any copy 0.333; with scores 0.223 and 0.358
    [B + D]: 1 copy: one copy 0.200, any copy 0.200; with scores 0.140 and 0.140
  the copies are not exactly alike: scores of interfaces treated as the same differ by up to 12.4% (B - C: 268; A - D: 306); descriptions of equivalent subunits by up to 2.5%
```

Haemoglobin (PDB 2QSP) has two alpha chains (A, C) and two beta chains (B, D). One copy at a time and with equal weights, the
six pairs are equally supported (0.20). By class, an alpha-beta dimer is already favoured over alpha-alpha or beta-beta
(0.33 against 0.20), and with the interface scores the alpha1-beta1 dimer comes first (0.40), the known first step of
haemoglobin assembly.

How the symmetries are found: colour refinement (Weisfeiler-Lehman) proposes which subunits can be equivalent, and a search keeps
the permutations that preserve the identical subunits, the kinds of interface, the binding dependencies and the competitions.
Two interfaces are of the same kind when they join the same types of subunit and, with `--score-column`, have scores within
`--symmetry-tolerance` (default 0.15); `--interface-class-column interface_kind` names the kinds explicitly. Without scores or
kinds, every alpha-beta interface of haemoglobin counts as the same, and the model has four symmetries where the structure has
two: the symmetries are those of the declared model, so declare the kinds of interface when they matter.

The line "the copies are not exactly alike" says how far the declared copies are from exact symmetry: here the two
alpha1-beta2 interfaces differ by 12.4% in size, within the tolerance of 15%, so they are treated as the same.

### Rules on any copy: `--dependency "A|C>B"`

With copies, a binding rule is usually about the protein and not about one particular copy: "a beta chain binds where an alpha
chain is already present", whichever alpha chain it is. A dependency can name a group, of which at least one member must be
bound first:

```
pcjigsaw-analyse examples/analyse/haemoglobin_2qsp_interfaces.csv --same A+C --same B+D --interface-class-column interface_kind \
    --dependency "A|C>B" --dependency "A|C>D" --intermediate B+D
```

```
Accepted model: 4 subunits, 6 interfaces, 3 independent loops, 2 binding dependencies, 0 competitions
Modular assembly: 12 assembly trees; 14 allowed subcomplexes
Intermediate B + D
  modular: on 0 of 12 (support 0.000)
    excluded because B is present without any of A, C, one of which must be bound before it
Symmetry: 2 symmetries of the model (the identity included), equivalent subunits: A = C; B = D
  assembly trees: 12; up to symmetry: 7  (reduction 1.71-fold)
```

The rule is an illustration of the notation, not a statement about haemoglobin. It removes the three trees that pass through
the beta-beta dimer and keeps both symmetries. Written for one named copy (`--dependency "A>B" --dependency "A>D"`), the same
idea would leave 6 trees and no symmetry, because it forbids the pathways that start from the other alpha chain. The group is
a set of subunits with a condition, that is, a hyperedge of the model; interfaces remain pairs. In the same way
`--competition "A|B|C"` states that at most one of several subunits can be in a complex. Rules on groups are read by every
analysis of the command (supports, reasons for exclusion, removed subunits, modules, bottlenecks, sensitivity, symmetry) and
are checked against an explicit listing of every pathway on several hundred random models (`tests/test_set_rules.py`). The
browser view and the teaching material read their own model files and use dependencies on single subunits.

### Proposing the copies: `--suggest-same`

```
pcjigsaw-analyse examples/analyse/haemoglobin_2qsp_interfaces.csv --proteins examples/analyse/haemoglobin_2qsp_proteins.csv \
    --score-column atom_pairs --suggest-same
```

```
Copies of one protein with the same interface pattern (descriptions within 5%):
  A + C  (haemoglobin alpha): differ by at most 2.5%; nearest other subunit at 0.5%
  B + D  (haemoglobin beta): differ by at most 1.2%; nearest other subunit at 0.5%
  to analyse them as copies:  --same "A+C" --same "B+D"
```

Every subunit is described by numbers computed from the model alone: its interfaces and their scores, its binding dependencies
and competitions, and, in three rounds, the same numbers of its neighbours (Weisfeiler-Lehman refinement in its continuous
form). Two subunits whose descriptions differ by at most `--same-tolerance` (default 0.05) are grouped. The interface pattern
cannot tell whether two subunits are the same protein: in haemoglobin an alpha chain is closer to a beta chain (0.5%) than to
the other alpha chain (2.5%). The command therefore groups copies of one protein only when `--proteins` names the protein of
each subunit (column `description`, as written by `pcjigsaw-extract --proteins-out`; another column with `--kind-column`).
Copies of one protein that sit in different surroundings are listed separately, since no symmetry exchanges them. Without
`--proteins`, the groups are positions that look alike, to be confirmed from the sequences.

The number of pathways falls by at most the number of symmetries (a ring of seven identical subunits: 462 assembly trees, 34 up
to symmetry). The larger change is in the supports: in a ring of seven alpha subunits on a ring of seven beta, a named
alpha-alpha dimer has support 0.12 and some alpha-alpha dimer 0.67 (`research/pcj_gfn/symmetry/`). `--intermediate` and
`--observed` subcomplexes are reported with their classes. In Python: `from pcjigsaw.analyse import symmetry`.

## Comparing two complexes: `--compare`

`--compare other.csv` answers two questions with one option.

**Two complexes with different subunits** (the same complex in two species, two paralogous complexes): how alike are their
interface patterns?

```
pcjigsaw-analyse examples/analyse/eif3_interactions.csv --compare examples/analyse/haemoglobin_2qsp_interfaces.csv
```

```
Comparison with examples/analyse/haemoglobin_2qsp_interfaces.csv  (5 and 4 subunits, 4 and 6 interfaces):
  Weisfeiler-Lehman distance: 2.049; relative: 0.179  (0 = the refinement cannot tell the two interface patterns apart; 2 levels)
  for each subunit, the subunit of the other complex with the most alike surroundings:
    Prt1  ~  B   difference 1.833
    ...
```

The distance is the Weisfeiler-Lehman distance of Chen, Lim, Memoli, Wan and Wang (ICML 2022). Each complex is taken as a
labelled Markov chain: from a subunit, a walk stays with probability 0.6 and otherwise moves to a neighbour, in proportion to
the interface scores. A subunit is labelled by its number of interfaces, their summed score, its binding dependencies and
competitions, and the number of subunits of the complex. The cost between a subunit of one complex and a subunit of the other
starts as the distance between their labels; at each level it becomes the smallest cost of transporting the walk from the one
onto the walk from the other, at the costs of the level before. The distance of a level is the smallest cost of transporting
one stationary distribution onto the other; it does not decrease with the level, and the levels are run until it stops growing
(`--compare-depth` sets a limit). The transport problems are solved exactly. The relative distance divides by the largest
possible value, so that it lies between 0 and 1. Names are not used.

**Two models of one complex** (two sources of evidence): when the two tables name the same subunits, the command adds the
comparison by name.

```
pcjigsaw-analyse examples/analyse/eif3_interactions.csv --compare examples/analyse/eif3_af3_interactions.csv
```

```
Comparison with examples/analyse/eif3_af3_interactions.csv  (5 and 5 subunits, 4 and 7 interfaces):
  Weisfeiler-Lehman distance: 1.768; relative: 0.145  (0 = the refinement cannot tell the two interface patterns apart; 2 levels)
  ...
  The two tables share 5 subunit names; compared by name:
    interfaces in both: 4; only here: none; only in the other: Nip1 - Prt1; Prt1 - Tif35; Tif32 - Tif35
    surroundings change most for: Tif35 (2.04); Nip1 (1.81); Tif32 (1.75); Prt1 (1.75); Tif34 (1.53)
    intermediates possible in both: 9; only here: 0; only in the other: 11. Largest changes of exact support:
      [Prt1 + Tif32]: 0.357 here, 0.140 in the other
      [Nip1 + Prt1]: 0.000 here, 0.211 in the other
      ...
```

The three interfaces that AlphaFold 3 adds to the literature network make eleven further intermediates possible and lower the
support of the Prt1-Tif32 dimer from 0.36 to 0.14. The comparison of the exact supports is made for up to 22 subunits.

`research/pcj_gfn/wl_distance/` checks the distance: it is 0 for a copy with renamed and reordered subunits; on 7ARC the
relative distance grows with the number of interfaces removed (0.012 for one of 46, 0.063 for eight, 0.19 for 32), and with
one or two interfaces removed 98% and 94% of the subunits still find themselves as their most alike partner. A distance of 0
means that Weisfeiler-Lehman refinement cannot tell the two patterns apart (a prism and the network K3,3 are such a pair); the
comparison by name and the exact supports then decide.
