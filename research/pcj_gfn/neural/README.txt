Neural GFlowNets tested against the exact calculation on 7ARC 

In the repository since v4.3.0rc1. The scripts read ../../ (the research/ folder); to use another copy:
  export PCJ_RESEARCH=<clone of protein-complex-jigsaw>/research
Python 3, NumPy, PyTorch (CPU is enough; all runs were made on two CPU cores).

  common.py, common_v2.py   exact teacher on bitmasks, the two scorers (pooled parts; flat), evaluation on all states of 7ARC
  train_flow.py   --objective tb|db --seed N --steps 2000 --batch 8     GFlowNet training on 7ARC, no exact answers (10-25 min)
  train_distill.py --arch hier|flat --protocol released|large --seed N  distillation on synthetic networks, then test on 7ARC (1-7 min)
  train_flow_v2.py --arch hier|flat --objective tb|db ...               same as train_flow.py, also for the flat network; checkpoints and resumes
  train_recursive.py --mode flow|distill --seed N                      PCJ-GFN, the network that mirrors the exact recursion (flow: 84-102 min; distill: <1 min)
                  --ablate scalars|size   without the graph encoder (four numbers per subcomplex) | size of the subcomplex only
                  --ablate wl             without the learned encoder: the four numbers and 90 fixed Weisfeiler-Lehman features of the subcomplex
                                          (18 min; results_wl/: seeds 22-24, weights tripled, and two further seeds of --ablate scalars)
                  --beta 3                multiplies the 7ARC weights
                  flow runs checkpoint every 50 steps and resume; several of the reported runs were resumed after interruptions
  aggregate.py    ranges over seeds -> results/summary_neural.json
  run_all.sh      the first set of runs (seeds 19, 20, 21) -> results/
  queue.tsv, run_queue.sh   the second set, 41 runs -> results_rerun/ : seeds 22, 23, 24 of every model; same-seed repeats
                  (recursive_distill_19, distill_hier_large_19, flow_tb_19); ablations (scalars, size); weights tripled (beta3);
                  flow_hier_tb_22 = pooled scorer, trajectory balance, 14,000 steps (computing time of PCJ-GFN)

"hier" in file names is the network with pooled parts (the pooled scorer: the architecture of the pre-release, there
called PCJ-HGTFlow); "recursive" is PCJ-GFN. Saved parameters (.pt) are included for PCJ-GFN only, to keep the archive small.

../check/   audit.py       data, exact teacher against brute force, measures against brute force, scan of the training loops
            baselines.py   policies without a network (uniform, weights, tree counts)      -> baselines.json
            beta_scan.py   the same with the weights multiplied by 1, 3, 6
            reevaluate.py  reloads saved parameters and recomputes every number            -> old_models.json, new_models.json
            combine.py     both sets of runs side by side                                  -> combined.json
            learned_values.py, fig_learned_values.py   learned log F against exact log Z for every subcomplex -> learned_values.json, figure
            (run from check/; the scripts read ../neural as laid out in this archive; reevaluate.py takes the results folder and the output file)
