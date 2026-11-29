Exact calculation on 7ARC, test of the released neural checkpoints against it, scaling, and (v91) the neural GFlowNet in neural/

Added to the repository in v4.3.0rc1 (folder research/pcj_gfn). The scripts read files of the repository:
  R = ..        (the research/ folder, when run from research/pcj_gfn)

Folders: neural/ and check/ (PCJ-GFN and the models compared with it), sweep/ (networks of different size and density),
incomplete/ (interfaces removed), composition/ (interface composition as a score), modules/ (complex I modules, complete complex 7ARD),
joinflow/ (the GFlowNet that proposes joins; 7ARC and the complete complex I). Each has its own README.
Structure files are not in the repository: run  bash research/pcj_gfn/fetch_structures.sh DIR  to download them from the PDB.

Run in this order (Python 3 with NumPy only; no PyTorch needed):
  python exact_7arc.py  R/results/7arc_contacts_annotated.csv     # counts, exact probabilities; writes exact_7arc.pkl (~6 s)
  python validate_port.py R                                       # NumPy port of the policy reproduces R/results/summary.csv to 1e-8
  python hgt_vs_exact_7arc.py R                                   # every state, every legal split; writes hgt_vs_exact_7arc.json (~80 s)
  python check_released_teacher.py R                              # the release's own ExactMerger gives the same log partition function (~1 min)
  python scaling.py 10 12 14 16 18 20                             # random networks with the connectivity of 7ARC (n=20 takes ~4 min)

Outputs of the runs reported in the manuscript: hgt_vs_exact_7arc.json, scaling.out
Chains are ordered alphabetically by chain identifier (B ... W, q, r).

Added in v90:
  python diagnose_without_exact.py R      # where the exact probability sits at the full complex; importance-weight check (~10 s)
Output: diagnose_without_exact.json
