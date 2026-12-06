# PCJ 5.4: Weisfeiler-Lehman features for the neural sampler

Version 5.4 adds one variant of the neural sampler PCJ-GFN to the research scripts, with its results. The tool `pcjigsaw-analyse`
and every earlier number are unchanged. `verify_paper.py` passes 110 of 110 checks (102 before, and 8 for the new results) and the
test suite passes.

## New
- **`train_recursive.py --ablate wl`** (`research/pcj_gfn/neural/`): PCJ-GFN with the learned graph encoder replaced by a fixed
  description of each subcomplex. Each subunit starts from its number of interfaces and their summed score inside the subcomplex;
  three rounds of Weisfeiler-Lehman refinement append what its neighbours carry; the subcomplex is described by the mean, maximum
  and spread of these values over its subunits (90 numbers, with the four summary numbers of `--ablate scalars`). Nothing in this
  description is learned, and it does not depend on the order or names of the subunits. A network of 12,289 parameters turns it
  into log F of the subcomplex, which enters the exact recursion as before.
- **Results on 7ARC** (`research/pcj_gfn/neural/results_wl/`, three seeds): mean total variation 0.033-0.034 from the exact split
  probabilities after 18 minutes of training. The learned encoder gives 0.029-0.031 after about 100 minutes, and the four numbers
  alone 0.050-0.052 after 4 minutes (two further seeds of that run are included). With the scores tripled the learned encoder
  stays ahead (0.070 against 0.102).
- **`sweep.py --kind gfn_wl`** (`research/pcj_gfn/sweep/`, results in `results_wl/`): the same on six synthetic networks of 12 and
  16 subunits at 15 minutes of training each.

## Checked
- New tests (`tests/test_wl_features.py`, run when PyTorch is installed): the description gives the same value when the subunits
  are renumbered; the other models are unchanged (PCJ-GFN keeps its 17,665 parameters and its released parameters still load); the
  stored runs agree with the article.
- The saved parameters of the three runs were reloaded and re-evaluated on every state of 7ARC, giving the stored numbers.
