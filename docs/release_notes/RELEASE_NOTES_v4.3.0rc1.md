# PCJ 4.3.0rc1: release candidate accompanying the submitted manuscript

The exact engine, the encodings and the teaching material are unchanged from 4.2.0rc1. This release adds a command for analysing a user's own complex and the analyses made for the manuscript.

## Added
- `pcjigsaw-analyse`: exact analysis of a user's own complex from a table of interfaces, with binding dependencies and
  competitions: allowed binding orders (nucleated assembly) and assembly trees (modular assembly), the support of
  intermediates, the reason when an intermediate is excluded, removal of a subunit or of each interface, interface
  scores and abundances. It reads the output of `pcjigsaw-extract`. Module `pcjigsaw.analyse`; examples in
  `examples/analyse/`; tests in `tests/test_analyse.py` (numbers of the manuscript, and agreement with
  `ExactSeedFlow` and `ExactMergerFlow` on random models).
- `pcjigsaw-contacts`: the interfaces between the chains of one structure of a complex (mmCIF or PDB), as a table for
  `pcjigsaw-analyse`, with the rule of the manuscript. On PDB 7ARC it gives the 46 interfaces and the atom-pair counts
  of the released table, and on 7ARD the 189 interfaces used for the complete complex I.
- `research/pcj_gfn/`: exact calculation on the 16-chain 7ARC network (30,846 subcomplexes, 1.2e13 assembly trees);
  PCJ-GFN, a neural GFlowNet that mirrors the exact recursion, with the models compared with it, controls and ablations;
  a comparison on networks of 8 to 16 subunits and three densities (174 runs); analyses of removed interfaces, of interface
  composition as a score and of the assembly modules of complex I.
- `research/pcj_gfn/joinflow/`: a GFlowNet that proposes joins, with a fixed backward policy. It needs no list of splits,
  recovers the exact log Z of 7ARC, and was run on the complete 51-chain complex I (PDB 7ARD).
- `REPRODUCIBILITY.md` and `RESULTS_INDEX.csv`: each reported result with its script, command and output.
- `figures/`: scripts for Figures 1 and 2 of the main text.
- `tests/test_pcj_gfn.py`: the interface networks of 7ARC and 7ARD, and the trained join-proposing GFlowNet against the exact log Z (skipped without PyTorch).
- Optional dependency group `gfn` (PyTorch, SciPy).

## Fixed
- `pcjigsaw-variant` / `analyse_perturbation`: when a component was declared unavailable, the dependencies on it were
  dropped, so the components that depend on it were reported as still incorporated (for example, 420 orders and a
  reachable target for the VAMP2 model without syntaxin-1A). They are now blocked, as in the manuscript: the target
  is unreachable and the largest complex is VAMP2, SNAP25, synaptophysin and alpha-synuclein.
- The example scripts import `pcjigsaw.prob` and run after installation from any folder.

## Changed
- `README.md` rewritten in the terms of the manuscript, with the new command first.
- Title of the accompanying manuscript in `CITATION.cff`.
- `research/README.md` marks the earlier PCJ-HGTFlow prototype as superseded.

## Limits
- The neural models use interfaces only, not binding dependencies or competitions.
- Results for the complete complex I are approximate and are comparisons within an interface-only model, not a validated order of assembly in the cell.
- `pcjigsaw-analyse --module "A+B+C"` (repeatable): known modules are assembled first and then treated as single units;
  the exact calculation is repeated on the network of units. Checked against the full calculation on 7ARC and by brute
  force on 160 random networks (tests/test_analyse.py).
- `research/pcj_gfn/joinflow/`: other backward and forward policies for the join sampler (`joinflow_pb.py`), and an exact
  check of the samples of the complete complex I on all subcomplexes of three to six chains (`check_small_exact.py`).
- `research/pcj_gfn/joinflow/joinflow_pb7ard.py`: the three backward policies on the complete complex I (51 chains). Six runs
  give log Z between 146.50 and 146.53; the maximum-entropy policy (`--pb orders`) is recommended for large complexes.
- `pcjigsaw-analyse --bottlenecks`: (1) interfaces without which the complete complex cannot form and subunits that hold the
  network together, (2) the support of every allowed subcomplex in one pass, with the best-supported subcomplex of each size
  and any obligatory intermediate, (3) the last join. Checked against explicit listing of all trees on 120 random models.
- `research/pcj_gfn/joinflow/join_orders.py` and `bottlenecks.py`: orders of joins per tree, and the same three bottlenecks
  from the weighted samples of 7ARC and of the complete complex I.
- `pcjigsaw-analyse --sensitivity`: experimental and computational-only interfaces are given separate uncertainties (gamma and
  rho) on their scores; the command reports the range of each support and the region in which one intermediate stays better
  supported than another (a breakdown frontier). Example `examples/analyse/eif3_af3_interactions.csv`; in the tests no score
  drawn inside the range leaves the bounds. For complexes of at most 16 subunits: the exact calculation is repeated in a
  fast form, and with more than ten interfaces the search for the bounds is guided (within 0.001 of the search over every
  extreme combination in 99% of 660 comparisons on small complexes).
- `research/pcj_gfn/composition/pilot_sensitivity.py`: the sensitivity analysis on the nine pilot complexes (three seconds).
