# PCJ 5.3: repeated subunits and symmetry

Version 5.3 adds one analysis to `pcjigsaw-analyse`, for complexes that contain several copies of the same subunit. Everything
in 5.0 to 5.2 is unchanged: the same engine, the same numbers. `verify_paper.py` passes 102 of 102 checks (93 before, and 9 for
the new analysis) and the test suite passes.

## New
- **`--same "A+C"` (repeat for each kind of identical subunit).** The command finds the symmetries of the model and reports
  - the number of assembly trees **up to symmetry**: trees that differ only in which copy is used are counted once;
  - for every pair of subunits in contact, and every `--intermediate` or `--observed` subcomplex, its class of equivalent
    copies, with the support of one copy and of **any copy** (the share of trees that contain at least one copy). The second is
    the value to compare with an experiment that cannot tell the copies apart.
- **How the symmetries are found.** Colour refinement (Weisfeiler-Lehman) proposes which subunits can be equivalent; a search
  keeps the permutations that preserve the identical subunits, the kinds of interface, the binding dependencies and the
  competitions. `--interface-class-column` names the kinds of interface; by default they follow the subunit types and, with
  `--score-column`, similar scores (`--symmetry-tolerance`, default 0.15).
- In Python: `from pcjigsaw.analyse import symmetry`.
- **Example:** haemoglobin from PDB 2QSP (`examples/analyse/haemoglobin_2qsp_interfaces.csv`): 15 assembly trees, 9 up to
  symmetry; the alpha1-beta1 dimer is the best supported class (0.40 with scores).
- **The results reported in the article** (Supplementary Section S7) are in `research/pcj_gfn/symmetry/`.

## Checked
- Two new tests. On more than 200 random models, with and without binding dependencies, the number of trees up to symmetry and
  the support of every class equal an explicit listing of all assembly trees, and every symmetry found maps the set of assembly
  trees onto itself. The haemoglobin values, the rings (a ring of n identical subunits has 2n symmetries) and the command line
  are checked.
