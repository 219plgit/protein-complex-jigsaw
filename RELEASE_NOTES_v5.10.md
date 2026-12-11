# PCJ 5.10: early joins count more, the size rule, and a comparison with existing methods

Version 5.10 follows version 5.9. It adds two options to `pcjigsaw-analyse`, one to `pcjigsaw-contacts`, and a comparison with
existing methods of predicting the assembly order. Without the new options every earlier number is unchanged.
`verify_paper.py` passes 167 of 167 checks (142 before) and the test suite passes (185 tests; 175 before).

## New in the tool
- **`pcjigsaw-analyse --join-weight time`** (with `--score-column`). The scores of the interfaces that a join closes are summed
  and divided by the time of the join: a subcomplex of k subunits is complete after k - 1 joins. Early joins therefore count
  more, and the trees of a network without loops are no longer equally probable. There is no free parameter. The default
  remains the join weight of the manuscript. In Python: `Model(..., join_weight="time")`.
- **`pcjigsaw-analyse --size-rule pairwise|subcomplex`** (with `--score-column`). The single assembly order that the size of the
  interfaces predicts (Levy et al. 2008; Marsh et al. 2013; Peterson et al. 2018), step by step; beside each subcomplex of the
  rule, the share of all assembly trees that contain it. Sizes within `--size-tolerance` (default 0.02) count as equal, and
  every order of equal sizes is followed. In Python: `pcjigsaw.analyse.size_rule(model, rule)`.
- **`pcjigsaw-contacts --descriptors`** adds, for every interface, the buried surface, five descriptors (shares of apolar, of
  hot-spot and of uncharged residues among the residues in contact; hydrogen bonds per 100 A^2; compactness of the less compact
  chain) and the column `assembly_score`: the descriptors combined, each weighted by how consistently it goes with early
  binding in 25 complexes of known assembly order. Use it as `pcjigsaw-analyse --score-column assembly_score`. Each of the 25
  complexes being scored with weights from the other 24, the most probable tree of PCJ with `--join-weight time` recovers 45 of
  66 reported subcomplexes (40 with buried surface alone), the pairwise size rule 48.3 (42) and the subcomplex size rule 48.5
  (45.3) (`research/pcj_gfn/heldout/importance_weighted_test.py`). The option also writes `atom_pairs_12`, the number of pairs of
  heavy atoms of the two chains within 12 A (see "Distances between atoms" below). The choice of descriptors was guided by the same complexes;
  on the five remaining heteromers of Marsh et al., read after the importances were fixed, the score was not better than buried
  surface (`marsh5_test.py`: three tetramers that every method solves; a 24-chain urease where the subcomplex rule recovers 4 of 4
  with buried surface and 3 with the score). The gain awaits confirmation on further complexes.
- **`pcjigsaw-contacts --buried-surface`** adds the column `buried_surface`: the solvent-accessible surface that two chains
  bury, S(A) + S(B) - S(AB) (Shrake and Rupley, probe 1.4 A, heavy atoms of protein residues).

## New: comparison with existing methods (`research/pcj_gfn/heldout/`, `research/pcj_gfn/joinflow/`)
A method predicts one assembly tree; a reported subcomplex is recovered when it is a subcomplex of the tree.

| Test | Subcomplex size rule | Pairwise size rule | PCJ, join weight time | PCJ, weight of the manuscript | Tree drawn uniformly |
|---|---|---|---|---|---|
| 21 complexes of Peterson et al. 2018, 52 reported subcomplexes, buried surface (`benchmark_test.py`) | 36.8 | 35 | 33 | 25.6 | 15.5 |
| the same, atom pairs | 31 | 31 | 31 | 23.2 | 15.5 |
| 4 complexes of Marsh et al. 2013, 14 reported subcomplexes, buried surface (`independent_test.py`) | 8.6 | 7 | 7 | 5.2 | 2.6 |

- Path-LZerD, which docks the subunits, recovers 35 to 37 of 58 steps on the 21 complexes as scored by its authors
  (`peterson2018_table2.json`).
- The join weight `time` was chosen after the first run on the 21 complexes, so its result there is a description; the four
  complexes of Marsh et al. played no part in the choice.
- Other forms of the join weight (`weight_variants.py`, 94 combinations) give 23 to 38 of 52; the best form differs between
  atom pairs and buried surface, and none was adopted.
- **Complete complex I (7ARD, 51 chains).** Known order of the modules: Q module with the membrane arm first, N module last.
  Over all triples of one chain of the N core, one of the Q core and one membrane chain, the known order is found in 0 (pairwise)
  and 0.25 (subcomplex) of the triples under the size rules with buried surface (`size_rule_7ard.py`), and is the most frequent
  under the networks that propose joins: 0.426 and 0.426 with all trees equal, 0.439 and 0.432 with the weight of the
  manuscript, 0.446 and 0.449 with the join weight `time` (two runs each; `joinflow.py --join-weight time`). On 7ARC the
  network with the join weight `time` gives log Z 30.950 against the exact 30.949 (`exact_7arc_time.py`). One complex: an
  illustration, not a benchmark.
- **Larger complexes with a known order (`large_test.py`).** RNA polymerase II of yeast (12 chains; three subassemblies) and the
  20S proteasome of yeast and of an archaeon (alpha ring first, then the beta subunits, then the two halves). PCJ is exact on
  the polymerase and on one half-proteasome. With buried surface: on the polymerase the size rules recover 2 of 6 reported
  subcomplexes and PCJ with the join weight `time` 1; on the yeast half-proteasome the size rules recover 1 of 3 and PCJ none,
  and the pairwise size rule puts two alpha chains together before the beta chain in every triple, PCJ with `time` in 0.43
  (0.40 by chance); on the archaeal half-proteasome every method builds the alpha ring first. Together with complex I the
  result on large complexes is mixed: the size rule is ahead on the yeast proteasome and PCJ on complex I.
- **One clock for the whole complex (`single_clock.py`).** A join weight in which the join made at step t of the whole
  assembly is divided by t, tested on every set. With standardised scores and buried surface it recovers 36 of 52 on the 21
  complexes and 8 of 14 on the four, and gives the known order of the modules of complex I in 0.75 of the triples, but it does
  not build the alpha ring of the yeast proteasome, and with atom pairs it recovers 27 of 52. With sizes relative to the mean
  it follows the size rule, on the proteasome and on complex I alike. No form is better on every set, and none was added to
  the tool.
- **Other descriptors of an interface (`composition_test.py`, `combined_score_test.py`, `hbond_disorder_test.py`).** Amino-acid
  composition as fractions, a fitted combination with buried surface, hydrogen bonds, and the compactness of each chain alone
  as a proxy for folding on binding. None improves on buried surface for the small complexes when read on complexes outside
  the choice (a fitted gain of up to 3 of 52 disappears when each complex is left out in turn). On RNA polymerase II and on
  complex I, hydrogen bonds, compactness and the apolar fraction give the known order more often than buried surface; each
  rests on one complex.
- **Roughness and single interfaces (`fractal_test.py`, `early_interfaces_test.py`, `declared_score_test.py`).** The fractal
  dimension of the interface surface follows buried surface and adds nothing beyond it. Over the 195 interfaces of the 25
  complexes with reported subcomplexes, interfaces that close early are larger (22 complexes against 2) and, apart from size,
  more apolar, poorer in Trp, Tyr and Arg, and less often involve a chain that is extended when alone (exploratory: fifteen
  comparisons). A score declared from these three tendencies does well on the complexes that suggested it and not on the others.
- **The shape of the interface region in three dimensions (`shape3d_test.py`).** Rugosity, interdigitation and distance from
  the least-squares plane of the atoms of the two chains at the interface. Interfaces that close early are rough and folded into
  each other: rugosity goes with closing early in 21 complexes against 3, nearly as consistently as buried surface (22 against
  2), and alone recovers 35 to 38 of 66 reported subcomplexes (buried surface 40 to 45). It rises with buried surface (Spearman
  0.87), and neither adds clearly to the other.
- **Distances between atoms (`distance_test.py`).** The number of atom pairs of the two chains within 12 A is the measure most
  consistently tied to closing early (23 complexes against 2) and follows buried surface (Spearman 0.99). As the size of an
  interface it raises PCJ with `--join-weight time` from 33 to 38 of 52 on the 21 complexes, above the buried-surface rule
  (36.7); the four complexes of Marsh et al. and PCJ on the larger complexes are unchanged. The correlation dimension of the
  interface region is 2.1 to 2.6 and, like rugosity, adds nothing beyond size. Repeated at ten distances from 4 to 24 A
  (`distance_profile_test.py`), the result is a smooth curve: the pairs in contact recover fewest (31 for PCJ), the count is best
  at 10 to 16 A (36 to 38) and declines beyond; the form of the distance profile carries no signal. The count grows with distance as
  for two compact solids in contact (exponent near 4, falling with distance), with no range that has a fractal dimension of
  its own (`fractal_distance_test.py`).
- **Close contacts by amino acid (`close_contact_test.py`).** The atom pairs within 4 A of each interface, divided by the amino
  acid that makes them and by class, as shares of the close contacts. None of 26 shares passes a correction for their number;
  the strongest tendencies are aromatic-aromatic contacts, His, Phe and Val with closing early, and Arg and polar-polar
  contacts with closing late.
- **Descriptors beyond size taken as a whole (`joint_descriptors_test.py`).** Twelve descriptors, each beyond size, on the 195
  interfaces of the 25 complexes, tested by shuffling the closing steps within each complex. Together they are associated with
  the order of assembly (p = 0.0006); a composite with equal weights and directions taken from the other complexes has a mean
  correlation of -0.28 with the closing step (15 complexes against 6, p = 0.018). Alone, the least compact chain and the polar
  share of the atom pairs at 5 to 10 A pass a correction for twelve. The strongest descriptor differs between complexes, and
  the twelve together do not recover more subcomplexes than the five of `assembly_score`. On the 20S proteasome of ten species
  (`proteasome_descriptors_test.py`) the polar share holds in the three archaea only, and the least compact chain is reversed in
  all ten: the alpha subunits, which form the first ring, are the less compact chains. The descriptors are tendencies.
- **Where buried surface and the atom-pair count disagree (`early_late_distance_test.py`, `proteasome_depth_test.py`).** For two
  interfaces of different closing steps that the two measures put in opposite order, the count within 12 A is right in all 17
  pairs of the 25 complexes (six complexes against none) and in 344 of 378 pairs of the proteasome of ten species (8 species
  against 0); on RNA polymerase II buried surface is right in 5 of 7. The pairs are near-ties in buried surface. Counts within
  4 to 8 A show no advantage. Atom pairs per A^2 are 2 to 8% more numerous in early interfaces (`depth_stats_test.py`; strongest
  at 8 A, p = 0.009, 0.09 after correction for ten distances).
- **The distances of bonding (`bond_range_test.py`, `polar_range_test.py`).** N/O pairs within 3.5 A per A^2 do not differ
  between early and late interfaces; carbon-carbon pairs within 4.5 A are 14% more numerous in early ones (17 complexes against
  8). Shell by shell, late interfaces have more N/O pairs at 5 to 6 A (20 complexes against 5, p = 0.001) and early interfaces
  more carbon pairs at 6 to 8 A (22 against 3, p = 0.00005); mixed pairs do not differ at any distance.
- **Bonds and steric hindrance (`steric_test.py`, `enclosure_test.py`).** A median interface has 12 hydrogen bonds between 10
  residue pairs beside 219 van der Waals contacts, the bonds spread over the interface as widely as the contacts, and 3 non-polar
  pairs per 100 contacts closer than 3.3 A; none of this separates early from late interfaces. Steric hindrance does order the
  chains: the share of a chain's surface that the other chains cover goes with early arrival in 15 complexes against 2
  (p = 0.002), and beyond the amount of interface in 12 against 4. In the 20S proteasome of ten species the alpha subunits are
  the more enclosed within a half-proteasome in all ten, and the beta subunits in the complete particle, the two halves joining
  after each is built.
- **Bonds in patches (`patch_test.py`).** The hydrogen bonds of an interface fall into a median of 4 patches and its contacts are
  shared among about 39 residues, the top one making 9% of them, so no interface rests on one residue. Early interfaces are the
  more resilient (the share of the top residue rises with the closing step in all 21 complexes where it is defined), and not
  beyond size: resilience is the size of an interface seen from another side.
- **Size, centre and context (`size_concept_test.py`, `centre_context_test.py`).** A flat footprint measures the size of an
  interface less well than buried surface, and weighting by rugosity or counting atom pairs within 12 A slightly better. The
  residues that make most contacts are central (165 interfaces against 27), with an apolar core and a charged rim. Interfaces
  share a median of 19% of their residues with a third chain, yet buried surface is additive over triples of chains (median
  difference 0.0%), which supports a join weight that sums the interfaces closed by a join.
- **A learned join weight (`learned_join_weight.py`).** The weights of the descriptors can be learned from complexes of known
  order: the recursion of the exact calculation is written for automatic differentiation and training maximises the support of
  the reported subcomplexes. With each of the 25 complexes read using weights from the other 24, the reported subcomplexes have
  a mean support of 0.31 (0.27 with buried surface; better in 15 complexes, worse in 10), and the most probable tree recovers
  35 of 66 (40 with buried surface). A version in which the weights depend on a Weisfeiler-Lehman description of the context
  does less well (0.28); with the main classes of descriptors only (size, apolar fraction, least compact chain) the two are level
  (0.30 and 0.30). A pilot: the learning works, and more complexes of known order are needed for a gain.
- **The learned score in the Weisfeiler-Lehman GFlowNet (`research/pcj_gfn/neural/results_learned/`).** `train_recursive.py` takes
  `--join-weight time` and `--scores`; its exact teacher agrees with the package to 1e-8 in log Z. PCJ-WLGFN trained on 7ARC
  with the weighting with time and the learned score is within 0.042 to 0.048 of the exact split probabilities in mean total
  variation (0.564 by chance; three runs), and log Z from 2,000 sampled trees is 30.517 to 30.525 (exact 30.519). With the
  weighting with time and atom pairs it is 0.042 (one run), and 0.033 to 0.034 with the weighting of the manuscript.
- **The two halves of the proteasome (`proteasome_halves_test.py`).** `large_test.py` scored one half-proteasome, and which half
  depended on the run. The half is now fixed (chains O to 2 of the yeast particle) and the eleven scripts built on it were run
  again; both halves are scored in the new script. They differ in one result: with the weighted score, PCJ builds the alpha
  ring in one half of the yeast particle (1 of 3 reported subcomplexes) and not in the other.
- **Folding together (`cofold_test.py`, `cofold_jobs.py`).** Pairs of chains that cannot be pulled apart in a straight line (25 of
  195 interfaces) close early, as large interfaces do, and not beyond their size; the position of an interface along the chain
  shows no relation with the order. `cofold_jobs.csv` lists 82 subcomplexes of nine complexes to predict by co-folding, each with
  its exact support, for a comparison of support with predicted interface confidence.
  `cofold_inputs.py` writes the inputs for the AlphaFold Server, ColabFold and Boltz, and `cofold_compare.py` makes the
  comparison once the predictions exist; no prediction or comparison is included.
- **Disordered regions (`disorder_test.py`).** With disorder predicted from the sequence (FoldIndex), interfaces whose residues
  are predicted unfolded on one chain close late (19 complexes against 5), and pairs in which both chains have predicted
  disorder tend to close early beyond size (17 against 7, p = 0.06). Twelve comparisons, uncorrected: a lead.
- **Two regimes, and descriptors as hypotheses (`descriptor_hypothesis_test.py`, `modules/regimes_7arc.py`).** The calculation
  runs without weights or with weights from a descriptor or an ensemble; the difference in the support of the reported
  subcomplexes tests the hypothesis that the descriptor carries. Size separates the regimes in 23 of 25 complexes; beside size,
  an extended chain, a polar layer behind the contact, residues predicted unfolded and dense hydrogen bonds go with closing
  last; the ensembles raise the support most (+0.25 and +0.31 in mean log support) and are level with buried surface. On 7ARC
  the N module core rises from a support of 0.005 without weights to 0.024 with the learned ensemble, and PCJ-WLGFN works in
  both regimes (mean total variation 0.027 without weights, `train_recursive.py --equal`; 0.042 to 0.048 with the ensemble).
- **Shapley values of the descriptors (`shapley_descriptors_test.py`).** Over all 256 ensembles of eight descriptors, size carries
  74% of the gain in support over the regime without weights and the compactness of the chains 33%; the other six have
  intervals that include zero, and three are negative. The best ensemble (size, hot-spot fraction, least compact chain, polar
  share) is not reliably better than size alone when chosen on the other complexes (14 against 10).
- **Clocks for modules (`module_clocks.py`)** and **the proteasome with the alpha ring entered as a rule
  (`proteasome_rule_test.py`)**: see `research/pcj_gfn/heldout/README.txt`.
- **The distance between complexes and evolution (`proteasome_species_test.py`).** The 20S proteasome of eleven species, six
  of them added for this test. As declared beforehand, the Weisfeiler-Lehman distance between two interface networks rises with
  the sequence divergence of the subunits: Spearman 0.45 over 55 pairs (permutation p = 0.002), 0.89 among the six eukaryotes.
  It levels off near 0.02 beyond about 50% divergence; no two proteasomes are further apart than 0.028, and none is nearer
  than 0.34 to any of 23 other complexes. Two independent structures of one species differ by 0.006 (human) and 0.008
  (yeast) (`proteasome_same_species_test.py`), so distances below about 0.009 are within the noise of structure determination and
  the distance does not resolve close relatives; with those distances set to the floor the correlations are unchanged.
- **How many complexes are large (`research/pcj_gfn/complex_sizes/`).** Of the 2,533 curated human complexes of the Complex
  Portal (file of 8 December 2026), 5.4% have more than 12 chains and 2.6% more than 20, so the exact calculation covers most
  complexes. The 66 entries above 20 chains are forms of a few machines (14 forms of the proteasome, 17 states of the
  spliceosome). The file itself is not included; the script and the counts are.

- **The weighted descriptor score on the benchmark of the article (`weighted_benchmark21_test.py`).** The totals of
  `importance_weighted_test.py` restricted to the 21 complexes of Peterson et al. and their 52 reported subcomplexes, the set on
  which the article compares methods, with the importances still taken from the other 24 complexes. Buried surface alone:
  pairwise rule 35.0, subcomplex rule 36.7, PCJ with time 33.0. With the weighted score: 37.5, 37.0, 38.0. PCJ gains the most and
  is then level with both rules; it is better in 4 complexes and worse in 2, which a sign test does not separate (p = 0.69).
- **Hydrogen bonding against van der Waals packing (`bond_ratio_test.py`).** The ratio of hydrogen-bond-range pairs to van der
  Waals contacts, used first as a correction factor on the size of an interface, size' = size x exp(c z). The grid of c peaks at
  -0.1 to -0.2 for every method: an interface rich in hydrogen-bond-range pairs behaves as a smaller one, so interfaces that pack
  close first and those that hydrogen-bond close later. With c chosen by leaving each complex out, PCJ with time recovers 36.0 of
  52 (33.0 at c = 0) and 43.0 of 66 (40.0), while the size rules do not gain (the subcomplex rule falls to 35.0 and 39.5). Used
  instead as a descriptor it adds nothing to the six already published (38.0 of 52 and 45.0 of 66, as without it), because it
  carries the same information as hydrogen-bond density: the same importance of -0.13, Spearman +0.815 between them over the 195
  interfaces and above +0.8 within 12 of the 25 complexes. The ratio is therefore reported as the physical reading of that
  descriptor, not as an independent one.

- **Flexibility against packing at an interface (`loop_features.py`, `loop_test.py`).** The residues in contact at each of the 365
  interfaces of the 28 complexes are classified as helix, strand or coil from the annotations of the deposited files. Beyond size,
  the coil fraction of an interface goes with closing late in 15 of 23 complexes and against it in 7 (median Spearman +0.289,
  permutation p = 0.0056), with strong exceptions (1HEZ -0.89, 1BXR -0.65, 1ES7 -0.71), so it is a tendency of the set and not a
  rule of each complex. A composite score with no weight searched - buried surface raised or lowered by how structured the
  interface is (helix + strand - coil) and by its share of hydrogen-bond-range pairs, each weighted by its importance computed from
  the other complexes - gives PCJ with time 37.0 of 52 reported subcomplexes and 44.0 of 66, against 33.0 and 40.0 for buried
  surface alone, and close to the 38.0 and 45.0 of the six-descriptor ensemble of `importance_weighted_test.py`. The two terms are
  not redundant: the structure term alone gives 33.0 and 41.0, the hydrogen-bond share alone 36.0 and 43.0 (`bond_ratio_test.py`).
  Added to the six-descriptor ensemble instead, the coil fraction dilutes it (37.5 to 36.0 of 52). On RNA polymerase II and the two
  half-proteasomes, which play no part in the importances, only the structure term can be read, and there the composite is a wash.

The structure files are not in the repository; the interface tables derived from them are (`benchmark_networks.json`,
`bsa_tables.json`, `independent_networks.json`, `large_networks.json`, `results/bsa_7ARD.json`).
