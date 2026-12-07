Checks of the Weisfeiler-Lehman distance of pcjigsaw-analyse --compare (Supplementary Section S12)

  wl_distance_checks.py   -> wl_distance_checks.json   (about eight minutes)
        1. a complex against a copy with renamed and reordered subunits: distance 0 (five example complexes)
        2. the prism against K3,3: distance 0, the pair that Weisfeiler-Lehman refinement cannot tell apart (Proposition S8)
        3. 7ARC against 7ARC with 1 to 32 of its 46 interfaces removed at random (40 draws each): the relative distance grows with
           the number removed, and the share of subunits that find themselves as their most alike partner falls
        4. the relative distances between the example complexes
        5. eIF3 from the literature against eIF3 from AlphaFold 3, compared by name: interfaces and intermediates that differ
The transport problems are solved exactly by pcjigsaw.analyse._transport; tests/test_analyse.py checks it against all permutations.
