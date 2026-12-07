Do interface scores improve the ranking of experimentally reported intermediates?  (Supplementary Section S7)

Ten complexes of 6 to 12 chains with reported intermediates, none used in the nine-complex pilot.
  set A  assembly order from experiment (Peterson et al. 2018, evidence code E): 1S5B, 3VYT, 4HI0, 4IGC, 3UKU, 4GWP
  set B  subcomplexes from mass spectrometry or solution disruption (Marsh et al. 2013): 1BXR, 1KRA, 2NS1, 1D09
The chain of every reported subunit was checked against the entity records of the mmCIF files (1KRA: gamma = A, beta = B, alpha = C).

  extract.py             mmCIF files -> networks.json (interface tables; the structure files are not kept here)
  heldout_test.py        the test fixed in advance: percentile of each reported intermediate among allowed subcomplexes of the same
                         size, interface scores (the weighting of the article) against uniform tree weights  -> heldout_test.json
  cohesion_test.py       a second weighting, fixed in advance: a weight on every intermediate, exp(lambda * internal interface size),
                         lambda = 0.5, 1, 2; held-out complexes and pilot                                  -> cohesion_test.json
  calibrated_test.py     lambda chosen on the pilot only (grid 0.02 to 2), applied once to the held-out complexes -> calibrated_test.json
  early_strong_test.py   are the interfaces that close early larger?  Spearman correlation between interface size and the size of
                         the smallest reported intermediate containing the interface; 19 complexes        -> early_strong_test.json

  python3 heldout_test.py networks.json; python3 cohesion_test.py networks.json; python3 calibrated_test.py networks.json; python3 early_strong_test.py networks.json

  assemble.py            builds an assembly that the deposited file defines by symmetry operations (checked: the trimer of 1KRA
                         rebuilt from 1KRA.cif is identical to the assembly file of the Protein Data Bank)
  species_test.py        the Weisfeiler-Lehman distance of pcjigsaw-analyse --compare on deposited structures: the two polymerases
                         in the crystal of 4IGC; urease of two bacteria (1KRA, 2UBP); haemoglobin of two species (2QSP, 2HHB),
                         each against the 19 other complexes                                               -> species_test.json
  evolution_test.py      the same over large evolutionary distances, with three rules fixed beforehand (the distance grows with
                         evolutionary distance; the order of the sizes of corresponding interfaces is kept; interfaces of one
                         species only are the smaller ones): the 20S proteasome of an archaeon, a bacterium, yeast, cattle and man
                         (1PMA, 1Q5Q, 1RYP, 1IRU, 4R3O) and RNA polymerase of two bacteria, an archaeon and yeast (4IGC, 1IW7,
                         2WAQ, 1WCM); haemoglobin of man and of a shark (2HHB, 1GCV, 1GCW); tables in evolution_networks.json                        -> evolution_test.json

Results.  Scores against uniform weights: better in 6 complexes, worse in 2, equal in 2 (sign test p = 0.29); mean percentile 0.74
against 0.69.  Without scores the reported intermediates are above the middle of their size-matched alternatives in 9 of 10
complexes, with scores in 10 of 10 (not fixed in advance).  The second weighting is worse than uniform weights on the held-out
complexes (2 or 3 better, 7 or 8 worse); calibrated on the pilot (lambda = 0.02) it is better in 2 and worse in 6.  Interfaces that
close early are larger in 15 of 19 complexes (2 the other way, 2 without a correlation; sign test p = 0.002).
Distance on deposited structures.  The two polymerases of 4IGC: 0.04, all six subunits matched to their counterpart.  Urease of
two bacteria: 0.007 (nearest other complex 0.17), all nine subunits matched to the same kind.  Haemoglobin of two species: 0.065,
but bovine haemoglobin is nearer to the GINS complex 2E9X (0.006), another tetramer in which every chain touches every other: with
four chains and six interfaces the pattern is too poor to tell complexes apart, and alpha and beta chains are not told apart.
Large evolutionary distances.  Proteasome: cattle and man 0.002, yeast and a mammal 0.011, the bacterium and the eukaryotes 0.017,
the archaeon and the others 0.019 to 0.022, against 0.35 or more to any other complex; between the eukaryotes every chain is
matched to the same of the fourteen proteins.  Polymerase: the two bacteria 0.045, archaeon and yeast 0.076; the bacterial enzyme
of six chains and the enzymes of 12 or 13 chains are at 0.32 to 0.34, two architectures for the distance.  In all eight pairs of
species the order of interface sizes is kept (Spearman 0.80 to 1.00), and the 12 interfaces found in one species only are all
below the median of the shared ones.  The alpha-alpha interface of the proteasome is 4.6 times the alpha-beta interface in the
archaeon, 2.6 to 2.7 times in the eukaryotes and 1.0 times in Rhodococcus, whose alpha subunits alone do not form rings
(Kwon et al. 2004, J Mol Biol 335:233); there the matching by pattern does not tell alpha from beta (13 to 18 of 28).
Haemoglobin of man and of the shark Mustelus griseus, both deoxy (2HHB, 1GCV): 0.006, against 0.045 to the nearest other complex;
the four chains are matched to the same kind and the five interfaces have the same order of size.  The shark form with carbon
monoxide (1GCW) keeps the five interfaces; the alpha-alpha contact and the contacts between the two alpha-beta dimers are smaller.
The bovine structure 2QSP, with a sixth small contact between the beta chains, stands apart from all three (0.065).
