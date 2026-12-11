# PCJ 5.0: the release accompanying the submitted manuscript

Version 5.0 contains the same engine and the same analyses as 4.3.0rc1 (see `RELEASE_NOTES_v4.3.0rc1.md` for the full list:
`pcjigsaw-analyse` with modules, bottlenecks and sensitivity to two sources of evidence, `pcjigsaw-contacts`, the neural
GFlowNets and their results). All numbers are unchanged; `verify_paper.py` passes 79 of 79 checks and the test suite passes.

## Changed since 4.3.0rc1
- **One vocabulary in the teaching material.** Worksheets, answer keys, printable pieces and the messages of `pcjigsaw-teach`
  now use the words of the manuscript: interface, binding dependency, competition, nucleus, binding order, assembly tree,
  subunit. Proposition numbers in the answer keys are those of the Supplementary Information (S1, S2, S4, S5). The keys of the
  answer files (`seeded`, `merger`, `histories`) are unchanged, so programs that read them continue to work.
- **Corrected example.** The VAMP2 command in `examples/analyse/README.md` listed four dependencies too many and returned
  252 assembly trees; with the six dependencies of the model it returns 252 binding orders and 536 assembly trees, as stated.
- **Guides.** The sensitivity example is given with its folder; `REPRODUCIBILITY.md` has the commands for bottlenecks,
  sensitivity, orders of joins and backward policies; `RESULTS_INDEX.csv` lists these results (29 rows) and 79 checks.
- **Trained models of the backward policies on the complete complex I are included** (`research/pcj_gfn/joinflow/results_pb7ard/*.pt`),
  so their evaluation can be repeated in about a minute.
- `research/pcj_gfn/joinflow/bottlenecks.py` says which script to run first when the samples are not there yet.
- `figures/` (the scripts for Figures 1 and 2 of the main text) is part of the release.

## Versions
The earlier words (seed, merger, contact, prerequisite, exclusion) remain in older scripts and in the names inside the
package; `README.md` lists them. The import name `scijigsaw` and the `scijigsaw-*` commands still work.
