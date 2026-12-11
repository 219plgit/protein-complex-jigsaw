A GFlowNet that proposes joins, with a fixed backward policy (Supplementary Section S10, "A sampler that proposes joins, and the complete complex I")

  joinflow.py       python joinflow.py --problem 7ARC|7ARD --minutes M --seed S [--batch 32] [--equal --tag _equal]
                    trains by trajectory balance, saves results/<problem>_s<seed><tag>.pt every 5 minutes (a run resumes from it) and writes results/<problem>_s<seed><tag>.json;
                    on 7ARC the result is compared with the exact answer (ref_reach.json, exact log Z 30.9458); --equal sets all scores to zero (every tree has weight 1)
  analyse_7ard.py   python analyse_7ard.py SEED SAMPLES [_equal]: samples assemblies of the complete complex and summarises them with importance weights -> results/analysis_7ARD_s<seed>.json
  run_7arc.sh       two seeds, 75 minutes each; run_7ard.sh, run_7ard_2.sh, run_7ard_3.sh: 7ARD, two seeds, 213 minutes in two stages, and the control with equal trees (108 minutes)
  results/first105  7ARD after the first 105 minutes of training
  joinflow_pb.py    python joinflow_pb.py --pb parts|orders|learned [--noprior] --minutes M --seed S: other backward policies on 7ARC (parts = the one used above;
                    orders = a part is split with probability proportional to its size minus one; learned = a second output of the network) and the forward policy
                    without the interface weights added to its scores -> results_pb/ ; run_pb.sh runs the four configurations, two seeds, 25 minutes each
  check_small_exact.py   python check_small_exact.py SEED SAMPLES: on 7ARD, every subcomplex of three to six chains built in the samples is compared with the exact
                    distribution of its last join -> results/small_exact_7ARD_s<seed>.json (the samples are cached in results/samples_7ARD_s<seed>.pkl, not included)
  joinflow_pb7ard.py   python joinflow_pb7ard.py --pb parts|orders|learned --seed S [--steps 10800 --stage-minutes 110]: the backward policies on the complete complex 7ARD,
                    trained for the same number of steps as the runs above, in stages that resume from a checkpoint -> results_pb7ard/7ARD_pb_<pb>_s<seed>.json
                    (log Z by importance sampling and effective sample size, 4000 samples); run_pb7ard.sh runs one stage for both seeds; log_pb7ard.txt is the training log
  join_orders.py    python join_orders.py (about four minutes; samples 8000 assemblies per run and stores them in results/samples_*.pkl): the number of orders of joins that build each sampled assembly tree of 7ARC and 7ARD -> results/join_orders.json
  bottlenecks.py    python bottlenecks.py (after join_orders.py, which stores the samples): from the weighted samples of 7ARC and 7ARD, the interfaces and chains every pathway needs, the best-supported subcomplex of each size and the last join -> results/bottlenecks.json
  --join-weight time   (joinflow.py; analyse_7ard.py SEED SAMPLES _time) the join weight "time" of pcjigsaw-analyse: the scores of the interfaces crossing a join are summed and
                    divided by the time of the join (number of chains of the new part minus one); --start CHECKPOINT starts from the network of another run.
                    Runs: 7ARC, seed 22, 25 minutes from results/7ARC_s22.pt (log Z against the exact 30.9491 of exact_7arc_time.py); 7ARD, seeds 22 and 23, 90 and 85 minutes
                    from the equal-tree networks -> results/*_time.json, results/analysis_7ARD_s<seed>_time.json; logs log_*_time_*.txt
  exact_7arc_time.py   exact log Z and supports of the known modules on 7ARC under both join weights -> results/exact_7ARC_time.json
  size_rule_7ard.py [7ARD.cif]   the pairwise and subcomplex size rules on the complete complex, with atom pairs and with buried surface, scored on the order of the
                    modules as in analyse_7ard.py -> results/size_rule_7ARD.json (buried surfaces kept in results/bsa_7ARD.json)
The 7ARC models were trained with an earlier version of the code that processed all pairs of parts; the present version processes only pairs that share an interface and gives the same results on them.
Requirements: Python 3 with numpy and PyTorch. About 1.3 GB of memory per run on 7ARD with --batch 32.
