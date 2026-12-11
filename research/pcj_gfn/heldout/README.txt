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

Comparison with existing methods of predicting the assembly order (added in version 5.10)
-----------------------------------------------------------------------------------------
benchmark_test.py       the 21 complexes of three to seven chains of Peterson et al. (2018, PLoS Comput Biol 14:e1005937), with an
                        assembly order from experiment.  A method predicts one assembly tree; a reported subcomplex is recovered when it
                        is a subcomplex of the tree.  Methods on the same interface tables: the pairwise and the subcomplex size rule,
                        the most probable tree of PCJ with the weight of the article and with the join weight "time", and a tree drawn
                        uniformly.  Sizes: atom pairs, and buried surface (bsa_tables.py -> bsa_tables.json).  The published results
                        of Peterson et al. (peterson2018_table2.json) are quoted beside them.  -> benchmark_test.json, benchmark_test.txt
                        Buried surface, of 52 reported subcomplexes: subcomplex size rule 36.8, pairwise size rule 35, PCJ with time 33,
                        PCJ with the weight of the article 25.6, uniform 15.5; Path-LZerD 35 to 37 of 58 as scored by its authors.
                        The join weight "time" was chosen after the first run of this benchmark: here it is a description.
independent_test.py     the same comparison on four heteromers of Marsh et al. (2013, Cell 153:461), which played no part in that
                        choice (independent_networks.json: interfaces with atom pairs and buried surface).  Of 14 reported
                        subcomplexes, buried surface: subcomplex size rule 8.6, pairwise size rule 7, PCJ with time 7, PCJ with the
                        weight of the article 5.2, uniform 2.6.  -> independent_test.json, independent_test.txt
weight_variants.py      other forms of the join weight on the 21 complexes (94 combinations): none is better with both measures of
                        size, so none was adopted.  -> weight_variants.txt
benchmark_networks.json interface tables of the six complexes of the benchmark that are not in networks.json or in the pilot
large_test.py           larger complexes with a known order: RNA polymerase II of yeast (1WCM, 12 chains; three subassemblies, Wild and Cramer
                        2012) and the 20S proteasome of yeast and of an archaeon (1RYP, 1PMA, 28 chains; alpha ring first, then the beta
                        subunits, then the two halves).  Size rules on the complete complexes; PCJ exactly on the polymerase and on one
                        half-proteasome.  -> large_test.json, large_test.txt (interfaces: large_networks.json)
                        Buried surface: polymerase, 6 reported subcomplexes: size rules 2, PCJ with time 1; yeast half-proteasome, 3
                        reported: size rules 1, PCJ 0, and the two alpha chains are together before the beta chain in all triples under the
                        pairwise size rule against 0.43 under PCJ with time; archaeal half-proteasome: every method builds the alpha ring.
single_clock.py         a join weight with one clock for the whole complex (the join made at step t is divided by t; states are sets of
                        parts), most probable history, on all the sets above and on complex I.  -> single_clock.json, single_clock.txt
                        With standardised scores and buried surface: 36 of 52 on the 21 complexes, 8 of 14 on the four, the known order
                        of the modules of complex I in 0.75 of the triples, but not the alpha ring of the yeast proteasome; with atom
                        pairs 27 of 52.  No form is better on every set; not adopted in pcjigsaw-analyse.
composition_test.py     amino-acid composition of the interfaces as a score (share of Trp, Tyr, Arg; of apolar residues; of residues other
                        than Asp, Glu, Lys; each alone and times buried surface; identical chains first), chosen on the 21 complexes and
                        read on the others.  Alone: 10 to 29 of 52; surface x apolar fraction: 37 with the pairwise rule (35), 34 with PCJ
                        with time (33).  Features: composition_features.py STRUCTURES_DIR -> composition_features.json
combined_score_test.py  buried surface times a fitted combination of the three fractions, for all interfaces or the small ones only;
                        fitted on all 21: up to 37.5; each complex left out in turn: 34.5, 31.8, 31 (no better than surface alone)
hbond_disorder_test.py  hydrogen bonds across the interface and the compactness of each chain alone (a proxy for folding on binding).
                        No gain on the 21 complexes; on polymerase II and on complex I they give the known order more often than
                        buried surface (one complex each).  Features: hbond_disorder_features.py -> hbond_disorder_features.json
fractal_test.py         roughness of an interface as the fractal dimension of its surface (fractal_features.py -> fractal_features.json):
                        27 of 52 alone, but it rises with buried surface (Spearman 0.80); the part beyond size is at chance
shape3d_test.py         the shape in space of the interface region (shape3d_features.py -> shape3d_features.json): rugosity,
                        interdigitation, distance from the least-squares plane, box dimension, packing, gap.  Rugosity goes with
                        closing early in 21 complexes against 3 (size: 22 against 2) and alone recovers 35 to 38 of 66 (size 40 to 45),
                        but rises with size (Spearman 0.87) and adds nothing beyond it (12 against 13); size beyond rugosity 17 against 8.
distance_test.py        distances between the atoms of the two chains (distance_features.py -> distance_features.json): pairs within 4, 8,
                        12 A, sum of 1/d^2, tightness, correlation dimension.  Pairs within 12 A: closing early in 23 complexes against
                        2 (median correlation -0.82), Spearman 0.99 with buried surface.  As the size of an interface, on the 21
                        complexes: pairwise rule 37.8 (35 with buried surface), subcomplex rule 35.5 (36.7), PCJ with time 38 (33);
                        no change on the four complexes of Marsh et al. or for PCJ on the larger ones.
                        Note: when a rule has more equally good trees than its limit (symmetric complexes), the mean is over those
                        within the limit and can differ by a few hundredths between runs.
distance_profile_test.py   atom pairs within ten distances (4 to 24 A), the pairs in each shell between two distances, and two
                        measures of the form of the profile (distance_profile_features.py -> distance_profile_features.json).
                        PCJ with time on the 21 complexes, pairs within 4, 5, 6, 8, 10, 12, 14, 16, 20, 24 A: 31, 31, 32, 32, 36, 38,
                        37, 37, 35, 35 (buried surface 33): a smooth curve with its top at 10 to 16 A.  The form of the profile
                        (share beyond 8 A; slope) carries no signal.
close_contact_test.py   close contacts (atom pairs within 4 A) by amino acid and by class, as shares of the close contacts of the
                        interface (close_contact_features.py -> close_contact_features.json).  None of 26 shares passes a correction
                        for their number; strongest tendencies: aromatic-aromatic contacts, His, Phe, Val with closing early, Arg and
                        polar-polar contacts with closing late.  No gain as descriptors of the weighted score.
fractal_distance_test.py   is the interface fractal?  The number of atom pairs within r grows nearly as a power of r, but the exponent
                        falls from 6.3 (4-5 A) to 4.2 (8-10 A) and 3.5 (20-24 A): two compact solids in contact (exponent 4), no
                        range with a dimension of its own.  The exponents do not go with closing early and add nothing to the score.
early_interfaces_test.py   single interfaces of the 25 complexes with reported subcomplexes (195): which properties go with closing
                        early.  Buried surface in 22 complexes against 2; beyond size, interfaces that close early are more apolar
                        (16 against 5), poorer in Trp, Tyr, Arg (17 against 6) and less often involve an extended chain (17 against 5);
                        fifteen comparisons, so leads only
declared_score_test.py  the three tendencies in one score without fitted weights: 40, 39, 35 of 52 on the 21 complexes that suggested
                        it, 6, 7, 6 of 14 on the four of Marsh et al., no gain on the larger complexes
importance_weighted_test.py   several descriptors in one score, each weighted by its importance (minus the median correlation with the
                        closing step), no weight searched; each of the 25 complexes scored with importances from the other 24.
                        Of 66 reported subcomplexes: pairwise rule 48.3 (42 with buried surface), subcomplex rule 48.5 (45.3), PCJ with
                        time 45 (40).  Importances: size +0.76, extended chain -0.45, hot-spot fraction -0.21, uncharged fraction +0.15,
                        hydrogen-bond density -0.13, apolar fraction +0.08.  This is the assembly_score of pcjigsaw-contacts --descriptors.
weighted_benchmark21_test.py  the same score on the 21 complexes of Peterson et al. alone, the set of the comparison with existing
                        methods in the article (52 reported subcomplexes), importances from the other 24 complexes as above.
                        Buried surface: pairwise rule 35.0, subcomplex rule 36.7, PCJ with time 33.0.  Weighted: 37.5, 37.0, 38.0.
                        PCJ gains most and is then level with both rules; better in 4 complexes and worse in 2 (sign test p = 0.69).
bond_ratio_test.py      the ratio of hydrogen-bond-range pairs to van der Waals contacts (bond_range_features.py) as a correction
                        factor on the size, size' = size * exp(c * z), and as a descriptor.  The grid of c peaks at -0.1 to -0.2:
                        an interface rich in hydrogen-bond-range pairs counts as smaller, that is, interfaces that pack close first.
                        With c left out: PCJ with time 36.0 of 52 (33.0 at c = 0) and 43.0 of 66 (40.0); the size rules do not gain
                        (subcomplex rule 35.0 and 39.5).  As a descriptor it adds nothing to the six (PCJ 38.0 of 52 and 45.0 of 66,
                        as without it), and it carries the same information as hydrogen-bond density: importance -0.13 for both,
                        Spearman between them +0.815 over the 195 interfaces and above +0.8 within 12 of the 25 complexes.
loop_features.py        helix, strand and coil fractions of the residues in contact at every interface of the 28 complexes, from the
                        annotations of the deposited files (python3 loop_features.py STRUCTURES_DIR -> loop_features.json; 365
                        interfaces).  Coil = in neither a helix nor a strand, the flexible part of an interface.
loop_test.py            is a coil-rich interface a late one, and does a score of packing and structure against flexibility order
                        assembly better?  Beyond size the coil fraction goes with closing late in 15 of 23 complexes and against it
                        in 7, median Spearman +0.289, permutation p = 0.0056; strong exceptions (1HEZ -0.89, 1BXR -0.65, 1ES7 -0.71).
                        Composite score, buried surface raised or lowered by two terms with no weight searched: with structure
                        (helix + strand - coil) and the hydrogen-bond share, PCJ with time recovers 37.0 of 52 and 44.0 of 66,
                        against 33.0 and 40.0 with buried surface alone and 38.0 and 45.0 for the six-descriptor ensemble; the size
                        rules gain little (33.5 and 34.5 of 52).  With the structure term alone: 33.0 and 41.0.  Added to the
                        ensemble the coil fraction dilutes it (37.5 -> 36.0 of 52).  On the three complexes that play no part in the
                        importances only the structure term can be read, and there it is a wash (1WCM: PCJ 1 of 6 either way, the
                        share of triples in the known order 0.250 -> 0.500; 1RYP 0.429 -> 0.238; 1PMA subcomplex rule 1 -> 0).
marsh5_test.py          the assembly_score on the five remaining heteromers of Marsh et al., read after the importances were fixed
                        (marsh5_networks.json: pcjigsaw-contacts --descriptors).  Three tetramers (1WBJ, 2F9Y, 1I7Q): every method
                        recovers all 4 reported subcomplexes with either score.  3QXE: one alpha-beta pair, no order to predict.
                        3QGA (24 chains): subcomplex rule 4 of 4 with buried surface, 3 with the score; pairwise rule 3.1 and 3.
                        The gain on the 25 complexes is not confirmed here.
module_clocks.py        one clock for each module of the interface network (communities weighted by buried surface): 36.5 of 52,
                        6 of 14; the communities of complex I are its known arms
proteasome_rule_test.py the yeast half-proteasome with "every alpha before every beta" entered as binding dependencies: 7.3 million
                        trees in place of 3.0e10; beta2 is the most probable first beta subunit, beta2-beta3-beta4 second of 35,
                        beta7 fifth of seven as the last
The complete complex I (51 chains) under the size rules and under the join weight "time": ../joinflow (size_rule_7ard.py, README.txt).

The distance between complexes and evolutionary distance (added in version 5.10)
---------------------------------------------------------------------------------
proteasome_species_test.py   the 20S proteasome of eleven species (three archaea, two bacteria, six eukaryotes; proteasome_species.json,
                        written by proteasome_species_networks.py STRUCTURES_DIR).  Hypothesis fixed before the calculation: the
                        Weisfeiler-Lehman distance between two interface networks rises with the sequence divergence of the subunits.
                        55 pairs: Spearman 0.45 (permutation p 0.002); six eukaryotes 0.89 (p 0.007); five prokaryotes 0.76 (p 0.05).
                        Largest distance between two proteasomes 0.028; smallest to one of 23 other complexes 0.344.
proteasome_same_species_test.py   the noise floor: a second structure of the human (5LE5) and of the yeast proteasome (5CZ4) against
                        the first (proteasome_same_species.json).  Human 0.0061, yeast 0.0085: as far as mouse and man (0.0059).
                        Distances below about 0.009 are within the differences between two determinations (7 of the 55 pairs); with
                        these set to the floor the correlations are unchanged (0.45, p 0.002; eukaryotes 0.89, p 0.008).

Descriptors beyond size taken as a whole, and the distances of bonding (added in version 5.10)
----------------------------------------------------------------------------------------------
joint_descriptors_test.py   twelve descriptors, each beyond size, on the 195 interfaces of the 25 complexes; the closing steps are
                        shuffled within each complex 5,000 times.  The whole set: sum of squared mean correlations 0.52 (0.13 under
                        shuffling), p = 0.0006.  One composite with equal weights and directions from the other 24 complexes: mean
                        correlation -0.28, 15 complexes against 6, p = 0.018.  Alone, the least compact chain (p 0.0004) and the polar
                        share of the atom pairs at 5-10 A (p 0.0006) pass a correction for twelve.  The strongest descriptor differs
                        between complexes (apolar fraction in 7, least compact chain in 6, ...).  Used together in the weighted score
                        the twelve do not recover more subcomplexes than the five of importance_weighted_test.py (40, 44, 37 against
                        48.3, 48.5, 45 of 66).
early_late_distance_test.py   where buried surface and the number of atom pairs within r put two interfaces of different closing
                        steps in opposite order, which is right.  At 12 A: 17 pairs, the pair count right in all (six complexes
                        against none, p 0.03; 13 of the pairs in 1RLB and 4GWP); at 4 A 25 against 33.  The pairs are near-ties in
                        buried surface (median difference 7%).  Run on import by depth_stats_test.py.
depth_stats_test.py     atom pairs within r per A^2 of buried surface, early against late interfaces: 2-8% more in early interfaces
                        up to 16 A, strongest at 8 A (18 complexes against 7, Wilcoxon p 0.009; 0.09 after Holm correction for ten
                        distances).
proteasome_depth_test.py   the same comparison on the 20S proteasome of ten species (proteasome_depth_features.json, written by
                        proteasome_depth_features.py STRUCTURES_DIR; rings found from the chain centroids).  Steps: alpha-alpha in a
                        ring, 1; alpha-beta and beta-beta within a half, 2; beta-beta between the halves, 3.  At 12 A the pair count
                        is right in 344 disagreements and buried surface in 34 (8 species against 0, two without disagreements); at
                        4-8 A neither is ahead.  The prediction that early interfaces have more pairs per A^2 is not supported
                        (the direction reverses with distance).  Either measure alone orders the steps weakly (52% and 54% of pairs).
                        On RNA polymerase II (not in a script of its own; large_networks.json with distance_profile_features.json) buried
                        surface is right in 5 disagreements at 12 A and the pair count in 2.
bond_range_test.py      atom pairs at the distances of bonding (bond_range_features.json, written by bond_range_features.py
                        STRUCTURES_DIR).  N/O pairs within 3.5 A per A^2: early/late 0.95, 12 complexes against 13; as the size of an
                        interface 28, 31, 30.5 of 66.  Carbon-carbon pairs within 4.5 A per A^2: 1.14, 17 against 8 (p 0.02); as the
                        size 39.7, 41.7, 38.  Shells of all pairs: 6-8 A 43.8, 44.1, 40; 8-10 A 45.4, 44.2, 44 (buried surface 42,
                        45.3, 40).
polar_range_test.py     pairs by class of atom, shell by shell (polar_range_features.json, written by polar_range_features.py
                        STRUCTURES_DIR).  N/O pairs at 5-6 A per A^2: early/late 0.82, 5 complexes against 20 (p 0.001); carbon pairs
                        at 6-7 A: 1.11, 22 against 3 (p 0.00005); mixed pairs: no difference at any distance.  Polar share of the
                        5-6 A shell lower in early interfaces in 19 complexes against 6 (p 0.00009).  Salt bridges within 4 A: no
                        difference; charged groups within 12 A, opposite or like: about 0.7.
proteasome_descriptors_test.py   the two descriptors that are significant alone, on the proteasome of ten species, with the size
                        lines of the 25 complexes (proteasome_descriptors_features.json, written by
                        proteasome_descriptors_features.py STRUCTURES_DIR).  Polar share at 5-10 A: as predicted in 7 species against
                        3 (p 0.34), clearly in the three archaea (0.36, 0.50, 0.85).  Least compact chain: opposite to the prediction
                        in all ten species (p 0.002): the alpha subunits, which form the first ring, are the less compact chains.
                        The descriptors are tendencies that vary between complexes; the assembly_score of pcjigsaw-contacts gives the
                        least compact chain a negative weight and so works against the known order in the proteasome.
steric_test.py          the bonding of an interface as a picture: a few distributed bonds among many contacts, without strain
                        (steric_features.json, written by steric_features.py STRUCTURES_DIR).  Median interface: 12 hydrogen bonds
                        between 10 residue pairs beside 219 van der Waals contacts (5.1 per 100); bonds spread over the interface
                        region as widely as the contacts (0.91 of its radius of gyration); 3.0 non-polar pairs per 100 contacts
                        within 3.3 A, none within 3.0 A in 115 of 195 interfaces.  None of these separates early from late
                        interfaces (the spread of the contacts does, 19 complexes against 4, and not beyond size).
enclosure_test.py       steric hindrance during assembly: chains that the others enclose arrive early (enclosure_features.json,
                        written by enclosure_features.py STRUCTURES_DIR PROTEASOME_DIR).  Share of a chain's surface covered by the
                        other chains against its arrival step: 15 complexes against 2 (p 0.002, median correlation -0.68); buried
                        surface of the chain 15 against 3; the fraction beyond it 12 against 4 (p 0.08).  The share of directions in
                        which the backbone can leave in a straight line is zero for 80 of 135 chains and does not discriminate.
                        20S proteasome of ten species: within a half the alpha subunits are the more enclosed in all ten; in the
                        complete particle the beta subunits are, the halves joining after each is built.
patch_test.py           bonds in patches and resilience to mutation (patch_features.json, written by patch_features.py STRUCTURES_DIR
                        PROTEASOME_DIR).  Hydrogen bonds in a median of 4 patches, the largest holding half; 9 of 165 interfaces have
                        them in one patch; 39 residues in contact, the top one making 9% of the contacts and the top three 24%.
                        Early interfaces are the more resilient (patches 1.30, 17 complexes against 3; share of the top residue 0.59,
                        21 against 2; effective number of residues 1.94, 20 against 3), and not beyond size (5 against 14, 8 against
                        14, 10 against 9).  As the size of an interface the effective number of residues recovers 43.5, 42.1, 41 of
                        66 (buried surface 42, 45.3, 40).  Proteasome of ten species, beyond size: more patches in early interfaces
                        in 9 species, a larger share in the top residue in all 10.
size_concept_test.py    other measures of the size of an interface in place of buried surface (python size_concept_test.py
                        [STRUCTURES_DIR]).  Of 66 (pairwise rule, subcomplex rule, PCJ with time): buried surface 42, 45.3, 40;
                        footprint on the least-squares plane 40.2, 39.4, 40; buried surface x rugosity 44.3, 46.0, 40; footprint x
                        depth 33.5, 34.0, 33; atom pairs within 12 A 44.8, 43.5, 45.  With the structures: the subcomplex rule with
                        the surface two subcomplexes really bury between them, 45.1 (45.3 with the sum over their interfaces);
                        the surfaces are in size_concept_surfaces.json.
centre_context_test.py  where the bonding lies and whether it depends on a third chain (centre_context_features.json, written by
                        centre_context_features.py STRUCTURES_DIR).  The residues that make most contacts are central in 165
                        interfaces against 27; apolar residues nearer the centre in 149 against 42, charged residues further out
                        in 143 against 37, hydrogen bonds slightly towards the rim (68 against 97).  A median of 19% of the residues
                        of an interface also touch a third chain, yet over 277 connected triples the three chains bury together a
                        median of 0.0% more than the sum of their pairs (-6% to +13%).  None of these goes with the closing step.

A learned join weight, and the two halves of the proteasome (added in version 5.10)
-----------------------------------------------------------------------------------
learned_join_weight.py  the weights of the descriptors learned from complexes of known order (python learned_join_weight.py --loo;
                        needs PyTorch).  The recursion of the exact calculation is written for automatic differentiation (log Z
                        agrees with the package to 1e-14 on the 25 complexes); the support of a subcomplex is the derivative of
                        log Z with respect to a bonus on it; training maximises the support of the reported subcomplexes.
                        "learned": six weights; "context": the weights corrected by a small network on a fixed Weisfeiler-Lehman
                        description of the surroundings of each interface.  Each complex read with weights from the other 24:
                        mean support of the reported subcomplexes 0.31 (learned), 0.28 (context), 0.27 (buried surface), 0.27
                        (fixed importances), 0.22 (uniform trees); learned against buried surface better in 15 complexes, worse in
                        10 (Wilcoxon p 0.13); the most probable tree recovers 35 of 66 (40 with buried surface, 45 with the fixed
                        importances).  A pilot: the learning works, and 25 complexes do not show a reliable gain.
                        --main: only the main classes of descriptors (size, apolar fraction, least compact chain), three weights
                        (learned_join_weight_main.json, .txt): mean support 0.30 (learned) and 0.30 (context; better than learned in
                        13 complexes, worse in 12), buried surface 0.27; the most probable tree recovers 40 and 39 of 66 (40).
                        With fewer descriptors the context no longer loses; a gain over buried surface is not shown (15 against 10).
                        The learned score in the sampler: ../neural/results_learned (PCJ-WLGFN on 7ARC, weighting with time).
proteasome_halves_test.py   both half-proteasomes of the yeast and the archaeal particle scored separately.  The two halves are
                        copies with slightly different coordinates.  Yeast, buried surface: the subcomplex size rule recovers 1 of 3
                        (two alpha first in 72% of triples) in the half of chains O to 2 and 0.67 (68%) in the other; PCJ with
                        time 0 (43%) in both.  With the weighted score PCJ with time recovers 0 (43%) in the first and 1 (100%) in
                        the other.  The archaeal halves agree.  large_test.py and the scripts built on it score the half of
                        chains O to 2 of the yeast particle (fixed in setup; before, the half depended on the run).
cofold_test.py          two ideas on folding together (cofold_features.json, written by cofold_features.py STRUCTURES_DIR).
                        Interlocked pairs, which cannot be pulled apart in a straight line: 25 of 195 interfaces, in 12 complexes;
                        large (median 3,623 A^2 against 1,597); the pair is a reported subcomplex for 9 of 25 (25% of the others).
                        Separability goes with closing late in 18 complexes against 5 (p 0.01), and not beyond size (11 against
                        13); joining them first does not improve the order (41.5, 45.3, 37 of 66 against 42, 45.3, 40).
                        Position of the interface along the chain (assembly during translation): no relation with the closing step
                        (13 complexes against 11; chain by chain 39 against 26, by complex 9 against 9).
cofold_jobs.py          a list of 82 subcomplexes to predict by co-folding for the nine complexes of six or seven chains
                        (cofold_jobs.csv): every pair in contact, the three best-supported triples and the reported subcomplexes
                        of up to four chains, one representative for each composition, each with its exact support.  The
                        predictions are not part of the package.
cofold_inputs.py        writes the input files for these predictions in three formats (AlphaFold Server batch JSON, ColabFold FASTA,
                        Boltz YAML), from the deposited sequences kept in cofold_sequences.json: python cofold_inputs.py OUT_DIR
cofold_compare.py       once predictions exist: reads their interface confidence (--table FILE.csv, --af3 DIR or --boltz DIR) and
                        compares it with the exact support, with experiment and with buried surface; with AlphaFold 3 output
                        also a pair alone against the same pair inside a triple.  No result of it is included.
disorder_test.py        disordered regions and folding together (disorder_features.json, written by disorder_features.py
                        STRUCTURES_DIR: residues missing from the structure, and segments predicted unfolded by FoldIndex).
                        Both chains with predicted disorder: closes early in 17 complexes against 7 beyond size (p 0.06), 9 against
                        8 as it is.  Interface residues predicted unfolded on either chain: closes late in 19 complexes against 5
                        (p 0.01), 17 against 6 beyond size (p 0.03).  Interlocked pairs do not differ from the others.
                        Twelve comparisons, uncorrected: a lead.
descriptor_hypothesis_test.py   two regimes of the exact calculation, without weights and with weights from a descriptor or an
                        ensemble; the difference tests the hypothesis "interfaces with more of it close first" (mean log support
                        of the reported subcomplexes, complex by complex, Wilcoxon test).  Size against no weights: +0.24, 23
                        complexes against 2.  Beside size: least compact chain -0.16 (6 against 19, p 0.0006), polar share at
                        5-10 A -0.16 (p 0.002), interface residues predicted unfolded -0.15 (p 0.008), hydrogen-bond density -0.11
                        (p 0.015): these close last.  Ensembles against no weights: +0.25 (fixed importances) and +0.31 (learned,
                        each complex left out); against buried surface +0.01 and +0.08 (15 complexes against 10 each).
                        On 7ARC: ../modules/regimes_7arc.py (N module core: support 0.005 without weights, 0.019 with one measure
                        and time, 0.021 and 0.024 with the ensembles); PCJ-WLGFN without weights: ../neural/results_learned
                        (train_recursive.py --equal; mean total variation 0.027).
shapley_descriptors_test.py   Shapley values of eight descriptors: the gain in mean log support of the reported subcomplexes from
                        adding a descriptor, averaged over all 256 ensembles (exact supports; directions as found in the tests
                        above).  Gain of the full ensemble over no weights +0.194: size +0.144 (95% interval +0.094 to +0.193),
                        least compact chain +0.065 (+0.008 to +0.120), hot-spot fraction +0.027, polar share +0.012, residues
                        predicted unfolded +0.011, hydrogen-bond density -0.014, apolar fraction -0.014, uncharged fraction
                        -0.037 (intervals of these six include zero).  Largest by complex: size in 9, hot-spot fraction 4,
                        unfolded residues 3, least compact chain 3, others 1-2.  Best ensemble: size, hot-spot fraction, least
                        compact chain, polar share (-1.463; size alone -1.568; all eight -1.582); chosen on the other 24 complexes
                        it gives -1.537, higher than size alone in 14 complexes and lower in 10 (p 0.46).
                        With co-folding predictions (--table results.csv, --af3 DIR or --boltz DIR) the predicted confidence of
                        each pair joins as a ninth player, on the complexes whose pairs all have a prediction
                        (shapley_with_confidence.json, .txt), computed from the predictions the user supplies.
segment_features.py     the segments an interface is built of: runs of residues in contact along a chain, from the annotations of the
                        deposited files (python3 segment_features.py STRUCTURES_DIR -> segment_features.json; 365 interfaces of the
                        28 complexes).  Per interface: the number of segments, the mean and longest run, how many runs lie in a
                        helix, a strand or neither, and the longest run inside a helix or a strand.  Interfaces are fragmented: 8.8
                        to 44.5 runs per chain, mean run 1.6 to 3.3 residues, so the patches of contact are short everywhere.
near_ties_test.py       when does the size of an interface decide the order, and what decides it when the sizes are alike?  Every
                        pair of interfaces of one complex that close at different steps is one trial (550 pairs over the 25
                        complexes), grouped by the ratio of the two buried surfaces; the direction of every quantity comes from the
                        other 24 complexes.  Buried surface orders 0.855 of the pairs beyond twofold, 0.851 at 1.5 to 2 times,
                        0.674 at 10 to 50% and 7 of 31 within 10%, where the smaller interface closes first in 24.  At those near
                        ties the composition orders instead: hot-spot fraction 26 of 31 (binomial p < 0.001), apolar and uncharged
                        fractions 24 of 31 (p = 0.003), hydrogen-bond density 21 of 30 (p = 0.043).  Per complex, the hot-spot
                        fraction holds a majority in 9 of the 10 complexes with near ties, the apolar fraction in 7, buried surface
                        in 2.  Cautions: the 31 pairs come from 10 complexes, 1D09 nine of them and 1RLB seven; conditioning on
                        equal size can invert a weak signal, which is what the buried-surface row shows; and the hot-spot fraction
                        names the same interface as the apolar fraction in 29 of the 31 pairs.  The segments add nothing where size
                        fails (their number follows size: 0.858 beyond twofold, 0.483 at the near ties; mean run, longest run and
                        segments per residue are at chance), and the one inversion among them, the shorter longest helical run
                        closing first in 27 of 30, picks the same interface as the failing size rule in 23 of them.
