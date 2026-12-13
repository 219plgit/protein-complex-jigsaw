# Release notes, version 5.13

The package itself is unchanged from version 5.12: same modules, same command line, same 168 automated
tests. What is new is research code for the experiments added to the manuscript, and the index that ties
each reported number to the script that produces it.

## New research scripts

- `research/pcj_gfn/neural/transfer_distance.py` — a sampler distilled on synthetic interface networks is
  applied, without further training, to every real complex with reported subcomplexes, and the error is
  recorded beside the Weisfeiler-Lehman distance from each complex to the nearest training network.
- `research/pcj_gfn/neural/transfer_distance_stats.py` — the statistics of that experiment with the complex
  as the unit of analysis: rank correlations, the number of chains partialled out, and three permutation
  tests, one of which permutes only within groups of equal chain count.
- `research/pcj_gfn/neural/transfer_distance_summary.py` — the same association against a plain summary
  distance built from the number of subunits and the interfaces per subunit.
- `research/pcj_gfn/neural/diagnostics_at_scale.py` — the same question on 120 held-out synthetic networks,
  comparing the distance with two quantities a model can compute about itself, the entropy of its policy and
  its flow-matching residual on the target network.
- `research/pcj_gfn/neural/real_diagnostics.py` — those predictors on the real complexes.
- `research/pcj_gfn/symmetry_gfn/class_convergence.py` — the probability that an assembly tree visits any
  member of a class of intermediates, computed exactly with equal weights and with the declared scores, and
  under the sampler; a tree that contains several members of a class counts once.
- `research/pcj_gfn/neural/objectives_matched.py` — flow matching, detailed balance and trajectory balance
  on one model, the same networks and the same wall clock.
- `research/pcj_gfn/heldout/descriptor_subsets_test.py` — the weighted descriptor score run for every
  subset of its five descriptors, with the importances taken from the other complexes as in the
  manuscript, and with the subset also chosen inside each fold so that no complex contributes to the
  choice of the descriptors used to score it.
- `research/pcj_gfn/heldout/proteasome_species_adjusted.py` — the distance between two proteasomes against
  the sequence divergence of their subunits, with the difference in interface count held fixed. All eleven
  structures have 28 chains, so chain count cannot confound that comparison.
- `research/pcj_gfn/neural/interface_baselines.py` — what rules that read the interface areas, but do none
  of the counting, achieve on the same complexes against the same exact probabilities. It includes the exact
  policy as a check on its own harness, which reproduces the exact probabilities to 6e-08.
- `research/pcj_gfn/neural/verify_transfer_results.py` — recomputes every number of those experiments from
  the stored runs, formats it as the manuscript does and reports whether it occurs in the text.
- `figures/make_fig_transfer_distance.py` — the figure of the transfer experiment.

## Rank statistics: ties

The scripts above first ranked values with an ordinal rank, an `argsort` of an `argsort`, which breaks ties
in whatever order the sort happens to give. Spearman's coefficient is defined with the average rank for tied
values. The number of subunits and the number of chains repeat values, so every correlation computed with
one of them held fixed was affected, while the unadjusted correlations, whose two variables have no ties,
were not. Each script now ranks with the average rank for tied values, in a helper that documents the
convention, and the manuscript carries the reruns. The largest change is the association between transfer
error and Weisfeiler-Lehman distance with the number of chains held fixed, which falls from +0.77 to +0.54
and from p = 0.005 to p = 0.09. Older analyses in this repository were already computing ranks correctly,
through `scipy.stats` or through their own tie-correcting helpers, and none of their numbers changes.

## Documentation

- `RESULTS_INDEX.csv` grows from 86 to 98 rows, with the new scripts, their commands and their outputs.
- `verify_transfer_results.py` reads its stored runs by paths relative to the repository and takes the
  manuscript files on the command line, so it runs wherever the repository is checked out. With no
  manuscript given it recomputes the values and prints them.

## Note on the published tag

Version 5.12 remains as published and is what the manuscript's earlier results were obtained with. This
release adds research code only; no result of version 5.12 changes.
