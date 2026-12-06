Which model works where: synthetic networks of different size and density (Supplementary Section S10, Table "sweep")

  sweep.py          one run: python sweep.py --kind base|distilled|gfn|gfn_noenc|tb --n 8..16 --dens 0.25|1|2 --beta 1|3 --g 0|1 [--minutes 15] [--outdir results]
                    a run whose result file exists is skipped; exact problems are cached in problems/ (created on first use)
  queue.txt, run_queue.sh     the 174 runs of the sweep, two at a time (15 minutes each for the trained models; about 24 hours on two cores)
  run_long.sh, run_long_noenc.sh   the 16-subunit dense network trained for 100 minutes -> results_long/
  summarise.py      mean divergence per method and condition -> sweep_summary.json
  results/, results_long/     one .json per run, with the problem description and all measures

Requirements: Python 3 with numpy and PyTorch. Keep this folder next to neural/ and check/, as in the archive.
Training is time-budgeted, so a repeat on another machine makes a different number of steps and gives slightly different numbers.

results_wl/   --kind gfn_wl: PCJ-GFN with fixed Weisfeiler-Lehman features in place of the learned encoder, 15 minutes each, on the six
              networks of 12 and 16 subunits with beta 1 (compare with gfn_* and gfn_noenc_* in results/). Run with --outdir results_wl.
