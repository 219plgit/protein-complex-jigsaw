# Protein Complex Jigsaw v5.12

Nothing in v5.11 changed. Two analyses are added, both about the limits of the size rule: what an interface is built of, and what
decides the order when two interfaces are of nearly the same size. The engine, the command line and every number of the manuscript
about the exact calculation are untouched.

## What is new

- **The segments an interface is built of (`research/pcj_gfn/heldout/segment_features.py`).** For each of the 365 interfaces of the
  28 complexes, the runs of residues in contact along a chain: how many, how long, and how many lie in a helix, a strand or
  neither. Interfaces are fragmented everywhere — 8.8 to 44.5 runs per chain, a mean run of 1.6 to 3.3 residues — so contact comes
  in short patches rather than in a few long stretches.

- **When size decides, and what decides when it does not (`near_ties_test.py`).** Every pair of interfaces of one complex that
  close at different steps is one trial, 550 pairs over the 25 complexes with reported subcomplexes, grouped by the ratio of the
  two buried surfaces; the direction of every quantity is taken from the other 24 complexes, so no complex contributes to its own
  prediction. Buried surface orders 0.855 of the pairs beyond twofold and 0.674 between 10 and 50%, but only 7 of the 31 pairs that
  differ by less than 10%, where the smaller interface closes first in 24. At those near ties the composition orders instead: the
  hot-spot fraction 26 of 31 (binomial p < 0.001), the apolar and uncharged fractions 24 of 31 (p = 0.003), the hydrogen-bond
  density 21 of 30 (p = 0.043). Per complex, the hot-spot fraction holds a majority in 9 of the 10 complexes in which near ties
  occur, the apolar fraction in 7 and buried surface in 2.

- **The segments add nothing where size fails.** Their number is a measure of size (0.858 beyond twofold, 0.483 at the near ties),
  and the mean run, the longest run and the number of segments per residue are at chance there. One inversion is reported rather
  than claimed: the interface whose longest run inside a helix is shorter closes first in 27 of 30 near ties, but it names the same
  interface as the failing size rule in 23 of them, so it carries the inversion of size rather than information of its own.

- **One sampler for many complexes (`research/pcj_gfn/neural/transfer_wl.py`).** The features of PCJ-WLGFN are fixed
  Weisfeiler–Lehman statistics of a subcomplex, so the same parameters can be read on any interface network. They transfer. With
  each of the 25 complexes with reported subcomplexes left out in turn and the sampler trained on the other 24, the mean total
  variation from the exact split probabilities is 0.011 against 0.105 for a policy with no network, lower in 23 of 25 complexes. On
  7ARC, which no run trained on, the sampler reaches 0.039–0.050 from a pool of synthetic networks of 6 to 14 subunits and
  0.041–0.048 from that pool together with the real complexes, against 0.553 for uniform choice — in six or seven seconds of
  training, where the same network trained on 7ARC itself reaches 0.026–0.028 in 39 minutes. What decides the accuracy is how large the training
  networks typically are: the real complexes have most of their mass at four to six subunits and give 0.086–0.101 on a 16-subunit
  complex, and adding them to the synthetic pool changes nothing.

- **How far above its training sizes (`transfer_sizes.py`).** The largest training network is varied and everything else held
  fixed. Read on 16 subunits, a pool that stops at 8 gives 0.067, at 12 gives 0.058 and at 14 gives 0.053; a pool that reaches 16
  gives 0.054, so covering the target size brings nothing. Extrapolating to twice the training size costs about 1.6 times the error
  of the best pool and is still seven times better than having no network. Two controls account for the pool of real complexes:
  25 synthetic networks over the same range of sizes give 0.057, and 25 over the sizes where the real pool has its mass give 0.105.
  Whether the networks are real makes no difference; their size does.

## Three cautions printed with the result

- The 31 near ties come from 10 complexes, of which 1D09 contributes nine pairs and 1RLB seven.
- Asking which quantity orders pairs of the same size whose closing steps differ can turn a weak signal into its opposite by
  construction, which is what the buried-surface row of the table shows.
- The hot-spot fraction names the same interface as the apolar fraction in 29 of the 31 pairs, so at near ties it is largely a
  surrogate for apolarity.

## The teaching material is not in this release

The printable pieces, the worksheets and their answer keys, and the commands that generated them (`pcjigsaw-teach`,
`pcjigsaw-tiles`, `scijigsaw-tiles`, the `pcjigsaw.education` package and the `education/` folder) are removed. They belong with
the separate paper on the teaching material and will return in the release that accompanies it. The engine, the command line, the
contact extraction, the browser view and the board renderer are unchanged, and the VAMP2 and eIF3 models the article uses are
still in `examples/`, where the test suite reads them: the counts of 252 nucleated orders, 536 assembly trees and the 336 to 252
revision are pinned by `tests/test_assembly.py`, `test_analyse.py` and `test_seed_contact.py` as before. The suite is 168 tests.

## Fixes from an independent review of the release candidate

- **Probabilities with very large weights (`src/pcjigsaw/flow.py`).** Merge or step weights near the top of the double range
  (10^200) overflowed when three were multiplied, so the total flow became `inf` and every split probability `NaN`. The
  probabilities are now summed in log space whenever the products overflow, and come out at 1/2 and 1/3 on the three-subunit
  cases where that is the answer; `log_flow` is available directly on both flows. `support` no longer returns a number it cannot
  compute: when the total overflows it says so and names the remedy. Four regression tests cover this.
- **Memory in batch analyses (`flow.py`).** The method caches were `functools.lru_cache` on the methods, which keeps `self` in a
  cache owned by the class, so every analysis made in a process stayed in memory. The caches now belong to the instance and are
  released with it; a test asserts that an analysis is collected when it goes out of scope.
- **Inference at the near ties (`near_ties_test.py`).** The 31 near ties come from 10 complexes, so the binomial test over pairs
  treats dependent observations as independent. The script now reports, beside it, a sign test over the complexes and a 95%
  interval from resampling complexes, and prints small p-values with their exponent instead of `0.000`. Only the hot-spot
  fraction survives the clustered test (majority in 9 of 10 complexes, sign test p = 0.021); the apolar and uncharged fractions
  do not (p = 0.34 and p = 1.0), and the manuscript now says so.
- **Release documentation.** `RESULTS_INDEX.csv` said 110 numerical checks where the verifier reports 167, and
  `REPRODUCIBILITY.md` still carried the earlier two-author wording for the manuscript. Both are corrected.

## Smaller changes

- `near_ties_test.py` also prints, and stores in its `.json`, the near ties per complex, the complexes in which each quantity holds
  a majority, and how often each quantity names the same interface as buried surface.
- `pcjigsaw-contacts` reads a structure file compressed with gzip, as the PDB serves them, so a downloaded `.cif.gz` needs no
  unpacking first.
- `README.md` gives the one-line install of a released version from the repository, naming the tag.
- `CITATION.cff`, `README.md`, `pyproject.toml` and `.zenodo.json` name one author, Pietro Liò, for this release and for the
  manuscript, and the deposit description covers the analyses added since v5.10.

## Reproducing

`segment_features.py` needs the structure files, as the other feature scripts do; `near_ties_test.py` reads the stored feature
files and runs in seconds:

```bash
cd research/pcj_gfn/heldout
python segment_features.py STRUCTURES_DIR    # -> segment_features.json (included)
python near_ties_test.py                     # -> near_ties_test.json, near_ties_test.txt
```
