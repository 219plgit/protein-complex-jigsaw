Incomplete evidence: which interfaces matter (Supplementary Section S5)

  incomplete_evidence.py   7ARC: each of the 46 interfaces removed in turn, and interfaces removed cumulatively (smallest first,
                           largest first, three random orders); exact calculation repeated each time -> incomplete_7arc.json
  incomplete_equal.py      the single removals again with all scores equal -> incomplete_7arc_equal.json
  contacts.py              interface networks from mmCIF coordinates (5 A, at least three residue pairs); no structure library needed
  incomplete_small.py DIR  the nine pilot complexes and the 1AJ8 control, from DIR/<PDB>-assembly1.cif -> incomplete_small.json
                           (download: https://files.rcsb.org/download/<PDB>-assembly1.cif for 1A0R 1IKN 1KF6 1VCB 2AZE 2BQ1 2E9X 2QSP 3FH6 1AJ8)
  7arc_contacts_annotated.csv   contact table of 7ARC, copied from research/results/ of the repository (v4.2.0rc1)
  ref_reach.json           supports of all intermediates in the complete 7ARC network (written by incomplete_evidence.py)

Requirements: Python 3 with numpy and PyTorch (PyTorch is imported by ../neural/common_v2.py; nothing is trained here).
Keep this folder next to neural/, as in the archive. No clone of the repository and no environment variable is needed.
Run from this folder:
  python incomplete_evidence.py      with the saved .json files present it finishes at once (prints DONE);
                                     delete incomplete_7arc.json and ref_reach.json to recompute everything
  python incomplete_equal.py         delete incomplete_7arc_equal.json first to recompute
  python incomplete_small.py DIR
