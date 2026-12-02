Assembly support as a score for candidate models (Supplementary Section S14)

The option of the tool is `pcjigsaw-analyse ... --observed A+B --candidate other.csv`. The scripts here are the test of the score
that is reported in the article; ascore.py is an independent implementation, and tests/test_analyse.py checks that the tool
gives the same numbers.

  ascore.py          exact number of assembly trees and exact support of every subcomplex of an interface network (equal weights,
                     modular assembly, optional binding dependencies); rank_score = the assembly score of the article
  decoys_7arc.py P   P = 0 or 1 (two halves, one per core): candidate networks of 7ARC with k native interfaces displaced, missing
                     or added -> decoys_7arc_P.json
  run_both.sh        runs both halves; a run resumes from the .json files (about 15 minutes on two cores)
  summarise.py       table and correlations -> decoys_7arc_summary.json (needs scipy)
  eif3_networks.py   all 728 connected interface networks of the five-subunit eIF3 core -> eif3_networks.json
