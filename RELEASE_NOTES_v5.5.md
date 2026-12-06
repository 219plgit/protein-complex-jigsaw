# PCJ 5.5: Weisfeiler-Lehman labels for the output of the neural sampler

Version 5.5 adds two research scripts with their results, and repairs one script of version 5.4. The tool `pcjigsaw-analyse` and
every earlier number are unchanged. `verify_paper.py` passes 123 of 123 checks (110 before, and 13 for the new results) and the
test suite passes.

## New
- **`research/pcj_gfn/symmetry_gfn/wl_grouping.py`**: pathways drawn by PCJ-GFN, and their intermediates, grouped up to symmetry.
  A subcomplex gets a label by Weisfeiler-Lehman refinement of its own interfaces. An assembly tree gets a label by one more
  refinement of the complex with the tree written on it: a subunit is coloured by the subcomplexes it passes through, an interface
  by the step at which its two subunits come together. Subcomplexes, or trees, with one label are counted as one.
- **The labels are exact on the complexes tested** (`results/`): on haemoglobin, a ring of seven and two stacked rings of three,
  five and seven subunits, and seven alpha on seven beta, the labels of subcomplexes are the classes under the symmetries (for
  example 873 classes for 6,093 subcomplexes). The labels of assembly trees are the classes counted by `pcjigsaw-analyse --same`:
  9, 34, 39 and 38,629.
- **Grouped output against exact answers**: on seven alpha on seven beta, the probability that a pathway passes through any copy
  of an intermediate agrees with the exact value for all 872 classes (largest difference 0.010). At 15 minutes of training the
  version with Weisfeiler-Lehman features reaches a mean total variation of 0.028, the learned encoder 0.037, four numbers 0.036.
- **`research/pcj_gfn/symmetry_gfn/wl_limits.py`**: what the Weisfeiler-Lehman description cannot tell apart. The version of
  PCJ-GFN built on this description (PCJ-WLGFN in the article) can be exact only if the exact value is the same for all
  subcomplexes with one description. A prism and the complete bipartite network K3,3 (six subunits with three interfaces each)
  have one description and one label, and 393 and 450 assembly trees: the counter-example. On 7ARC and on the six complexes with
  repeated subunits, one description never covers two exact values.

## Repaired
- `research/pcj_gfn/sweep/sweep.py` stopped with an error in version 5.4 (it read one line too many of `train_recursive.py`). The
  stored results were produced by the working script and are unchanged.

## Checked
- New tests (`tests/test_wl_grouping.py`, run when PyTorch and networkx are installed): labels against symmetries on three
  complexes; the any-copy support of the haemoglobin dimers against `pcjigsaw-analyse --same`.
