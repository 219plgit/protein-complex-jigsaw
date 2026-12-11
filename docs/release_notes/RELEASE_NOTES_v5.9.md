# PCJ 5.9: tests of the interface scores and of the Weisfeiler-Lehman distance on deposited structures

Version 5.9 follows version 5.7; no version 5.8 was published. It adds analyses with their data and results, and the README was revised. The tool `pcjigsaw-analyse` and every earlier number are unchanged.
`verify_paper.py` passes 142 of 142 checks (131 before) and the test suite passes (175 tests).

## New: `research/pcj_gfn/heldout/`
Do interface scores rank experimentally reported intermediates above other allowed subcomplexes of the same size more often
than uniform tree weights do? Ten complexes of 6 to 12 chains, none used in the nine-complex pilot: six with an assembly order
from experiment (Peterson et al. 2018) and four with subcomplexes from disassembly (Marsh et al. 2013). The rule of each test
was written down before the calculation; the chain of every reported subunit was checked against the mmCIF entity records.

- **Scores against uniform weights (`heldout_test.py`)**: better in 6 complexes, worse in 2, equal in 2 (sign test p = 0.29);
  mean percentile of the reported intermediates 0.74 against 0.69. The two complexes with at most two loops of interfaces show
  no difference. Not fixed in advance: with or without scores, the reported intermediates lie above the middle of their
  size-matched alternatives (10 and 9 of 10 complexes).
- **A weight on intermediates (`cohesion_test.py`, `calibrated_test.py`)**: exp(lambda x internal interface size), which favours
  large interfaces closed early. Worse than uniform weights on the held-out complexes at lambda 0.5, 1 and 2; chosen on the pilot
  alone (lambda = 0.02) it is better in 2 held-out complexes and worse in 6. A negative result.
- **Interfaces that close early are larger (`early_strong_test.py`)**: in 15 of 19 complexes (2 the other way; sign test
  p = 0.002), in line with Levy et al. (2008) and Marsh et al. (2013).

- **The Weisfeiler-Lehman distance on deposited structures (`species_test.py`, `assemble.py`)**: the two polymerases in the
  crystal of 4IGC are at 0.04 and all six subunits are matched to their counterpart; urease of two bacteria (1KRA, 2UBP) at
  0.007, against 0.17 to the nearest of 19 other complexes, with all nine subunits matched to the same kind. Haemoglobin of two
  species (0.065) is not told apart from other tetramers in which every chain touches every other: the limit of a small network.
- **Large evolutionary distances (`evolution_test.py`)**: the 20S proteasome from an archaeon to man (0.002 between cattle and
  man, 0.011 between yeast and a mammal, about 0.02 between the archaeon and the eukaryotes, 0.35 or more to any other complex)
  and RNA polymerase (two bacteria 0.045; archaeon and yeast 0.076). In eight pairs of species the order of the sizes of
  corresponding interfaces is kept (Spearman 0.80 to 1.00), and the 12 interfaces found in one species only are among the
  smallest. The alpha-alpha interface of the proteasome is as small as the alpha-beta interface only in Rhodococcus, whose alpha
  subunits alone do not form rings. Haemoglobin of man and of a shark, both deoxy, are at 0.006, against 0.045 to the nearest
  other complex.

The structure files are not in the repository; `networks.json` holds the interface tables derived from them, and `extract.py`
gives the commands to download the files and rebuild it.
