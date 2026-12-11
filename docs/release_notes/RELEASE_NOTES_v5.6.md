# PCJ 5.6: proposing the copies of a subunit, and a distance between two complexes

Version 5.6 adds two options to `pcjigsaw-analyse` and one line to the output of `--same`. Every earlier number is unchanged.
`verify_paper.py` passes 130 of 130 checks (123 before) and the test suite passes.

## New in `pcjigsaw-analyse`
- **`--suggest-same`** proposes the groups for `--same`. Every subunit is described by numbers computed from the model alone
  (its interfaces and their scores, its binding dependencies and competitions, and in three rounds those of its neighbours:
  Weisfeiler-Lehman refinement in its continuous form). Subunits whose descriptions agree within `--same-tolerance` (default
  0.05) are grouped, and each group is reported with how far it is from exact equivalence. With `--proteins` (column
  `description`, or `--kind-column`), only copies of one protein are grouped, and copies in different surroundings are listed.
- **`--same` now reports the departure from exact symmetry**: the largest difference between the scores of interfaces that are
  treated as the same, and between the descriptions of equivalent subunits (haemoglobin 2QSP: 12.4% and 2.5%).
- **`--compare other.csv`** compares two complexes. It gives the **Weisfeiler-Lehman distance** of Chen et al. (ICML 2022)
  between their interface patterns, with each complex taken as a labelled Markov chain and the transport problems solved
  exactly; the complexes need not have the same subunits (two species, two paralogous complexes). When the two tables name the
  same subunits (two models of one complex), it adds the comparison by name: the interfaces present in only one, the subunits
  whose surroundings change most, and the intermediates whose exact support changes most.

## Checked
- `research/pcj_gfn/wl_distance/wl_distance_checks.py`: distance 0 for a renamed copy and for the prism against K3,3; on 7ARC
  the relative distance grows with the number of interfaces removed (0.012 for one of 46, 0.19 for 32).
- New tests in `tests/test_analyse.py`. New example file `examples/analyse/haemoglobin_2qsp_proteins.csv`.
