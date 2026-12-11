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
                  --join-weight time      the weighting in which early joins count more (pcjigsaw-analyse --join-weight time), in the
                                          exact teacher and in training; --scores FILE.json gives each interface of 7ARC a score in
                                          place of its atom pairs; --outdir DIR
                                          results_learned/: PCJ-WLGFN (--ablate wl --steps 1500) with the weighting with time and the
                                          score learned in ../heldout/learned_join_weight.py (learned_7arc.json, written by
                                          learned_scores_7arc.py STRUCTURES_DIR), seeds 22-24: mean total variation 0.042-0.048 from
                                          the exact split probabilities (0.564 by chance), log Z from 2,000 sampled trees 30.517-30.525
                                          (exact 30.519); and one run with the weighting with time and atom pairs (0.042)
                  --equal                 no weights: every assembly tree counts the same; results_learned/: seeds 22 and 23,
                                          mean total variation 0.027, log Z from sampled trees 30.114 and 30.117 (exact 30.120)
                  --ablate wl2            a larger fixed description: four rounds, a third channel (a signed logarithm of the
                                          score, which the weighting with time makes negative), sums beside means, and a deeper
                                          head standardised by a LayerNorm (83,314 parameters against 29,954).  It is worse:
                                          results_ablate2/, mean total variation 0.068 without weights and 0.056 with the
                                          weighting with time and the learned score, against 0.027 and 0.042 for --ablate wl.
                  --exact-base K          subcomplexes of K subunits or fewer take their exact log Z from the recursion, which is
                                          cheap there, so that the network learns only the sizes whose cost motivates a sampler.
                                          Also worse (results_ablate2/, 0.036 and 0.048 with K=4): the error at sizes up to K
                                          becomes zero and the error just above it grows, because the policy depends on
                                          differences of log F and a fixed base leaves a seam.
                  flow runs checkpoint every 50 steps and resume; several of the reported runs were resumed after interruptions.
                                          A leftover .ckpt makes a new run of the same name resume instead of starting afresh:
                                          remove it to repeat a run.
                  results_longer/         three seeds of --ablate wl at 3,000 steps for each of the three weightings, which halves
                                          the error of the reported runs of 1,500 steps and is the best the sampler does here:
                                          with atom pairs 0.026-0.028 (39 minutes a run; 0.033-0.034 at 1,500 steps, and
                                          0.029-0.031 for the learned encoder in about 100 minutes), with the weighting with time
                                          and the learned score 0.034-0.041 (0.042-0.048 at 1,500), and without weights 0.0234-0.0238 (0.027 at 1,500 steps).
                                          Averaging log F over the three seeds (ensemble_eval.py) gives 0.0257 with atom pairs,
                                          0.0232 without weights and 0.0338 with the weighting with time, better than any
                                          single run except where one seed is weak: with the weighting with time the two
                                          better seeds give 0.0332 and all three 0.0338, an ensemble being only as good as
                                          its members.  ensemble_equal.json, ensemble_time-learned.json,
                                          ensemble_interfaces.json hold the numbers.
  ensemble_eval.py DIR [DIR ...] --weighting equal|time-learned|interfaces
                  averages log F over the runs found in those folders (a geometric mean of the flows; the policy depends on
                  differences of log F, and the runs differ most in the level), prints each run and the ensembles, and takes each
                  run's description, exact base, weighting and beta from its .json so that runs of one kind are not read as another
  transfer_wl.py  one sampler for many complexes: can PCJ-WLGFN be read on a complex it was never trained on?  Its features are
                  fixed Weisfeiler-Lehman statistics of a subcomplex, so the same parameters apply to any interface network.
                  log F is regressed on the exact log Z of the training complexes (the distillation above) and the policy is then
                  compared with the exact split probabilities of a complex that was not trained on.
                  python3 transfer_wl.py [--steps 3000] [--seeds 22 23 24] [--loo-seeds 1] -> transfer_wl.json, transfer_wl.txt
                  Each of the 25 complexes with reported subcomplexes left out in turn, trained on the other 24: mean total
                  variation 0.011 against 0.105 for uniform choice, lower in 23 of 25 (the two others have a single split and both
                  give 0.000); on the largest, 1D09 with 12 subunits and 1,219 states, 0.064 against 0.340.
                  7ARC, never trained on, from three pools (three seeds, 3,000 steps, 6-7 s of training each):
                    the 25 real complexes (3-12 subunits)      mean TV 0.086-0.101, tree KL 0.69-1.17 nats, log Z error +3.6..+5.3
                    96 synthetic networks (6-14 subunits)      mean TV 0.039-0.050, tree KL 0.11-0.21,      log Z error +0.3..+1.9
                    both pools together (121 networks)         mean TV 0.041-0.048, tree KL 0.12-0.23,      log Z error +0.9..+1.4
                  Uniform choice on 7ARC is 0.553; the same network trained on 7ARC itself reaches 0.026-0.028 in 39 minutes
                  (results_longer/) and PCJ-GFN 0.029-0.031 in about 100 minutes.  What decides the accuracy is the range of sizes
                  the pool covers, not whether its networks are real: adding the real complexes to the synthetic pool changes
                  nothing, and the real pool alone, which stops at 12 subunits, is the weakest of the three on a 16-subunit complex.
                  The class is taken from the source of train_recursive.py, so this script cannot drift from the published model.
  transfer_sizes.py   how far above its training sizes can the sampler be read?  The largest training network is varied and
                  everything else held fixed; the sampler is read on networks of 12, 14 and 16 subunits that are in no pool, and
                  on 7ARC.  python3 transfer_sizes.py [--min-subunits 6] [--max-subunits 8 10 12 14 16] [--graphs 48] [--steps 3000]
                  -> transfer_sizes.json, transfer_sizes.txt.  Mean total variation, three seeds, 48 networks per pool:
                    trained up to      12 subunits  14 subunits  16 subunits  7ARC
                     8 subunits            0.043       0.057        0.067     0.074
                    10 subunits            0.040       0.052        0.059     0.057
                    12 subunits            0.041       0.051        0.058     0.055
                    14 subunits            0.037       0.047        0.053     0.042
                    16 subunits            0.038       0.048        0.054     0.046
                  Uniform choice is 0.358, 0.455, 0.535 and 0.553 on the same four targets.  Extrapolation is gentle: a pool that
                  stops at 8 subunits, read on twice that size, is about 1.6 times less accurate than the best pool and still
                  seven times better than no network, and covering the target size brings nothing (16 is no better than 14).
                  Two controls explain why the pool of real complexes in transfer_wl.py does worse (0.086-0.101 on 7ARC): with 25
                  synthetic networks of 6 to 12 subunits, the range of the real pool, the result is 0.057
                  (transfer_sizes_control_6to12.*), and with 25 of 4 to 7 subunits, where the mass of the real pool lies, it is
                  0.105 (transfer_sizes_control_4to7.*).  What matters is therefore how large the training networks typically are,
                  not whether they are real complexes and not the largest size the pool happens to reach.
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
