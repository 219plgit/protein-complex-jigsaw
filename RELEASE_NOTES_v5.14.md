# Release notes, version 5.14

Two additional outputs and one correction to the command line. Everything reported in the article is
unchanged: the exact calculation, its results and the research code behind them are the same as in 5.13.

## Added

- `pcjigsaw-analyse --reliability` gives, for each subunit, how far an approximate answer can be trusted
  around it. The exact calculation reaches about twenty densely connected subunits; above that a complex is
  studied with a sampler, and the useful question becomes where in the complex its answer is sound. Three
  properties of the interface network are reported, with the subunits ranked by them:

  - how many interfaces the subunit has;
  - how far it sits from the weakest cut of the network, by the eigenvector of the second eigenvalue of the
    Laplacian;
  - the algebraic connectivity of the network with the subunit removed.

  The three agree: an approximate answer is least sound around peripheral subunits. The output costs a
  Laplacian eigendecomposition and needs neither the exact calculation nor a trained sampler, so it can be
  had as soon as a proposed complex exists, which is what makes it useful while designing one.

  The three properties were chosen by measurement, not by argument. In
  `research/pcj_gfn/neural/subunit_reliability.py` the error of a sampler distilled on generated networks
  was measured against each of them, across the subunits of one network so that the size of the complex is
  held fixed. Over 90 dense networks of twelve to sixteen subunits the rank correlations with the error ran
  from -0.44 to -0.52 for the number of interfaces (the expected sign in 89 of 90 networks), +0.48 to +0.58
  for the distance from the cut (87 of 90), and +0.39 to +0.56 for the connectivity without the subunit (89
  of 90). On sparse networks, built as a spanning tree with a few interfaces added, the same three were
  stronger and agreed in all 90. The summed interface score of a subunit carried no signal and is not
  reported.

  Three further scripts record where the whole-complex form of this came from:
  `wl_state_distance.py`, which finds that the Weisfeiler-Lehman distance to a training pool predicts the
  error of a sampler only through the size of the subcomplex; `design_trust_region.py`, which holds the
  number of subunits fixed and finds that the distance measures how dense a network is, and in the opposite
  direction to the obvious one; and `combinatorial_trust.py`, which finds that the algebraic connectivity of
  the interface graph predicts the error better than that distance and as well as quantities that need the
  exact calculation.

- `pcjigsaw-analyse --intermediate A+B+C --evidence-shapley` divides the support of a named subcomplex
  between the interfaces of the model. `--remove-each-interface` asks what happens when one interface is
  taken away; this asks the same of every subset of them and gives each interface its Shapley value, the
  gain it brings when it joins a set of interfaces, averaged over every order in which the set could have
  been assembled.

  The value of a set of interfaces is the support of the subcomplex in the model that has only those
  interfaces, and it is zero whenever the complete complex cannot form from them. That convention is a
  choice, and it is printed with the result: it charges an interface both for the pathways it opens and for
  holding the complex together, so an interface that only connects the network scores above one that only
  reorders the pathways. Because the empty set has value zero, the values add up exactly to the support
  under the whole model, and the output states whether they do.

  On the eIF3 model the support 0.1579 of Prt1+Tif34+Tif35 divides into +0.0428 for Tif34-Tif35, +0.0424
  for Prt1-Tif35 and +0.0359 for Prt1-Tif34, the three interfaces of the subcomplex itself; +0.0332 and
  +0.0235 for the two that hold the rest of the complex on; and -0.0050 and -0.0150 for Prt1-Tif32 and
  Tif32-Tif35, which open pathways that reach the complete complex without passing through the subcomplex.

  Every subset is evaluated, so the cost doubles with each interface. `--shapley-limit` refuses a model
  with more than fourteen of them.

## Corrected

- `pcjigsaw-analyse --sensitivity --computational A` ended in `IndexError: tuple index out of range`
  instead of explaining the mistake. `--computational` names an interface, so it takes two subunits joined
  by a plus sign, as its help text says (`--computational Prt1+Tif35`). A value without the plus sign now
  gives `a computational interface must be given as A+B: 'Prt1'` and exit status 2, the same behaviour as
  an interface that is absent from the model.

The automated test suite grows from 168 tests to 177.
