# PCJ 5.7: binding rules on any copy of a subunit

Version 5.7 adds binding rules on groups of subunits to `pcjigsaw-analyse`. Every earlier number is unchanged. `verify_paper.py`
passes 131 of 131 checks (130 before) and the test suite passes (171 tests).

## New in `pcjigsaw-analyse`
- **Rules on any of several subunits.** `--dependency "A|C>B"`: at least one of A, C must be bound before B. With copies of
  one protein, this states a rule about the protein instead of one named copy, which keeps the symmetry of the model and the
  pathways that start from the other copy. `--competition "A|B|C"`: at most one of them in a complex. The group with its
  condition is a hyperedge of the model; interfaces remain pairs.
- Every analysis of the command reads these rules: counts, supports, reasons for exclusion, removed subunits, modules,
  bottlenecks, sensitivity, symmetry, and the descriptions used by `--suggest-same` and `--compare`.
- Example (an illustration of the notation): with each beta chain of haemoglobin 2QSP requiring an alpha chain, whichever, 12 of
  the 15 assembly trees remain, both symmetries are kept, and there are 7 pathways up to symmetry; written for one named copy,
  the rule would leave 6 trees and no symmetry.

## Repaired
- A subcomplex given both as `--intermediate` and as `--observed` was listed twice in the output of `--same`.

## Checked
- `tests/test_set_rules.py`: on about 1,400 random models with dependencies on groups, the numbers of binding orders and of
  assembly trees, the supports of intermediates, the count up to symmetry and the count with modules equal an explicit listing
  of every pathway, written from the definitions and sharing no code with the calculation.
- The browser view and the teaching material read their own model files and use dependencies on single subunits.
