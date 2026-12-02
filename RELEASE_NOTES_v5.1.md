# PCJ 5.1: the assembly score

Version 5.1 adds one analysis to `pcjigsaw-analyse`. Everything in 5.0 is unchanged: the same engine, the same numbers.
`verify_paper.py` passes 93 of 93 checks (79 in version 5.0, and 14 for the new analysis) and the test suite passes.

## New
- **Assembly score: `--observed "A+B"` (repeat).** A score for a predicted complex against subcomplexes observed in experiments,
  for example by native mass spectrometry or complexome profiling. For each observed subcomplex the report gives its exact
  support, how it compares with the other subcomplexes of its size, and the reason when the model does not allow it. The score
  is 1 when every observed subcomplex is the best supported of its size and 0 when none can form. No reference structure is
  needed.
- **Ranking candidate models: `--candidate other.csv` (repeat).** Several interface tables of the same complex, for example
  from different prediction tools or different models of one tool, are ranked by assembly score.
- In Python: `from pcjigsaw.analyse import assembly_score, rank_candidates`.
- **The test reported in the article** (Supplementary Section S14) is in `research/pcj_gfn/assembly_score/`: 353 candidate
  networks of the peripheral arm of complex I (PDB 7ARC) and all 728 interface networks of the eIF3 core, with the result for
  every candidate. The score follows the share of native interfaces (Spearman 0.87).
- Worked example in `examples/analyse/README.md`, with a third table (`eif3_candidate_misplaced.csv`) in which one interface
  was moved on purpose.

## Checked
- Four new tests: the score equals an explicit listing of every assembly tree on 150 random models, with and without binding
  dependencies; the eIF3 values and the ranking; the weighted supports; and agreement of the tool with the independent script
  on 7ARC.
- `_Engine.all_supports()` (the support of every subcomplex in one pass) equals `modular_support` for every subcomplex.
