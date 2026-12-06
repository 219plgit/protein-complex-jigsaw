Weisfeiler-Lehman labels for the output of the neural sampler (Supplementary Section S10.7)

  wl_grouping.py --net hb|ring7|stack3|stack5|stack7|a7b7 [--kind gfn_wl|gfn|gfn_noenc] [--minutes 2] [--seed 22]
        1. gives every subcomplex a label by Weisfeiler-Lehman refinement of its own interfaces, and every assembly tree a label by one
           more refinement of the complex with the tree written on it; checks the labels against the exact symmetries of the complex
           (found by search) and, for subcomplexes, against an exact test of sameness up to relabelling (networkx)
        2. trains PCJ-GFN on the complex by flow matching (the loop of ../sweep/sweep.py) and scores it against the exact calculation
        3. compares, for every class of intermediates, the probability that a pathway of the sampler passes through at least one copy
           with the exact value; both are computed without sampling error
        4. lists every assembly tree when they are few (classes and their probabilities), or samples 20,000 pathways and groups them

  wl_limits.py
        the limit of the description on which the Weisfeiler-Lehman version of PCJ-GFN is built: the prism and K3,3 have the same
        description and 393 and 450 assembly trees; on the complexes of the article, the largest gap of the exact log Z among
        subcomplexes with the same description (zero)                                              -> results/wl_limits.json

results/   seed 22.  hb, ring7, stack3: 2 minutes of training; stack5: 5 minutes; stack7, a7b7: 15 minutes.
           a7b7 also with the learned encoder (gfn) and with four numbers per subcomplex (gfn_noenc), 15 minutes each.
           *_22.json: all numbers; log_*.txt: the printed summary.

hb is haemoglobin with the interfaces and scores of PDB 2QSP. The rings are idealised networks. a7b7 has illustrative scores
(alpha-alpha 1.0, alpha-beta 0.3 and -0.3, beta-beta -1.0, as standardised scores).
tests/test_wl_grouping.py repeats the comparison of the labels with the symmetries on hb, ring7 and stack3, and compares the any-copy
support of the haemoglobin dimers with pcjigsaw-analyse --same.
