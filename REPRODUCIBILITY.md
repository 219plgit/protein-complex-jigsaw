# Reproducing the results of the manuscript

*Protein Complex Jigsaw: exact counting and evidence-based weighting of protein complex assembly pathways* (Liò).
`RESULTS_INDEX.csv` lists, for each reported result, the script, the command and the output. Outputs given as `(printed)` are printed by the command; the logs of the runs behind the manuscript are in the folder `verification_logs/` of the reproducibility package that accompanies the submission.

## Where things are

| Path | Contents |
|---|---|
| `src/`, `examples/`, `tests/` | the exact engine, the encodings and the tests |
| `reproduce_all.py`, `verify_paper.py`, `scripts/` | counts, supports and checks for eIF3, VAMP2/SNARE and the proteasome; GTEx weighting; disassembly |
| `research/pcj_gfn/` | exact calculation on 7ARC; PCJ-GFN and the models compared with it (`neural/`, `check/`); networks of different size and density (`sweep/`); interfaces removed (`incomplete/`); interface composition (`composition/`); complex I modules (`modules/`); the GFlowNet that proposes joins, 7ARC and the complete complex I (`joinflow/`). Results, logs and trained models are included. |
| `figures/` | Figures 1 and 2 of the main text |
| `research/hgtflow/`, `research/*.py` | the earlier neural prototype (PCJ-HGTFlow), kept for the record; superseded by `research/pcj_gfn/` |

To analyse a complex of your own, see `README.md` (`pcjigsaw-analyse`).

## Setting up

    python -m pip install -e ".[dev,gfn]"                 # gfn adds PyTorch and SciPy, needed by research/pcj_gfn only
    bash research/pcj_gfn/fetch_structures.sh structures  # PDB files (7ARC, 7ARD, pilot complexes); not kept in the repository

## Quick check (about two minutes)

    python reproduce_all.py
    python verify_paper.py                                 # 167 numerical checks
    python -m pytest -q                                    # includes the trained join-proposing GFlowNet against the exact log Z of 7ARC
    cd research/pcj_gfn
    python exact_7arc.py ../results/7arc_contacts_annotated.csv        # 30,846 subcomplexes, 1.2e13 trees, log Z = 30.9458
    cd modules && python c1_contacts.py ../../../structures            # 7ARC: 46 interfaces; 7ARD: 51 chains, 189 interfaces

## Bottlenecks, sensitivity and the samples of the complete complex

    pcjigsaw-analyse research/results/7arc_contacts_annotated.csv --columns chain_a chain_b --score-column atom_pairs --bottlenecks   # 9 s
    pcjigsaw-analyse examples/analyse/eif3_af3_interactions.csv --score-column interface_residues --dependency "Tif34>Tif35" \
        --intermediate Tif34+Tif35 --intermediate Prt1+Tif34 --sensitivity --evidence-column evidence                                # 3 s
    python research/pcj_gfn/composition/pilot_sensitivity.py                                                                       # 3 s
    pcjigsaw-analyse examples/analyse/eif3_af3_interactions.csv --dependency "Tif34>Tif35" --observed Tif34+Tif35 --observed Prt1+Tif34 \
        --observed Prt1+Tif34+Tif35 --candidate examples/analyse/eif3_interactions.csv                                               # assembly score, 1 s
    (cd research/pcj_gfn/assembly_score && ./run_both.sh && python summarise.py && python eif3_networks.py)                        # the test of Section S14, 15 min
    pcjigsaw-analyse examples/analyse/haemoglobin_2qsp_interfaces.csv --same A+C --same B+D --score-column atom_pairs           # pathways up to symmetry, 1 s
    python research/pcj_gfn/symmetry/symmetry_examples.py                                                                        # the tables of Section S7, 5 s
    (cd research/pcj_gfn/neural && python train_recursive.py --mode flow --seed 22 --steps 1500 --batch 4 --ablate wl)              # WL features in place of the encoder, 18 min
    (cd research/pcj_gfn/sweep && python sweep.py --kind gfn_wl --n 16 --dens 1 --beta 1 --g 0 --minutes 15 --outdir results_wl)     # one synthetic network, 15 min
    (cd research/pcj_gfn/symmetry_gfn && python wl_grouping.py --net a7b7 --minutes 15)                                          # WL labels for the output of the sampler, 15 min (--net hb: 2 min)
    cd research/pcj_gfn/joinflow
    python join_orders.py                                   # samples 8000 assemblies per run of 7ARC and 7ARD (four minutes), counts orders of joins
    python bottlenecks.py                                   # uses the same samples
    python joinflow_pb7ard.py --pb orders --seed 22         # stored model of a backward policy: repeats its evaluation with new samples (one minute)

The sampling in `join_orders.py` is seeded and returns the stored numbers exactly. The evaluation in `joinflow_pb7ard.py` draws new
samples, so log Z and the effective sample size agree with the stored ones within sampling error (146.51 and 53% against 146.50 and 51%).

## Things to know

- Neural training is seeded, but the reported runs were stopped by time and several were resumed from checkpoints, so a
  new run will be close to, not identical with, the reported one. The trained models are included so that the reported
  evaluations can be repeated exactly. All runs were made on two CPU cores.
- The 7ARC models of the join-proposing GFlowNet were trained with an earlier version of the code that processed all
  pairs of parts; the present version processes only pairs sharing an interface and gives the same results on them.
- Results for the complete complex I (51 chains) are estimates, since the exact calculation ends at about 20 subunits. They are checked
  by the agreement of six runs with three backward policies on log Z, by the effective sample size, and by comparing every sampled
  subcomplex of three to six chains with the exact calculation (`joinflow/check_small_exact.py`).
- Section numbers quoted inside older scripts refer to earlier drafts of the manuscript; `RESULTS_INDEX.csv` gives the current ones.
- The experiments on transfer, on the diagnostics of transfer error, on the classes of intermediates and on
  the three training objectives are in `research/pcj_gfn/neural/` and `research/pcj_gfn/symmetry_gfn/`, with
  their stored runs beside them as `.json` and `.txt`. `research/pcj_gfn/neural/verify_transfer_results.py`
  recomputes every number of those experiments from the stored runs and checks that it occurs in the
  manuscript. It reads the stored runs by paths relative to this repository and takes the two `.tex` files
  of the submission as `--main` and `--supp`; with neither given it recomputes the values and prints them.
- Rank correlations in those scripts use the average rank for tied values, the convention Spearman's
  coefficient is defined with. This matters wherever the number of subunits or of chains is held fixed,
  because both repeat values; see the note in `RELEASE_NOTES_v5.13.md`.
- Training runs are stochastic. The scripts take `--seeds`, the reported runs used 22, 23 and 24, and the
  stored `.json` files hold the per-seed values, so the statistics can be recomputed without retraining.
- Versions used for the last check: Python 3.13, NumPy 2.5, SciPy 1.18, PyTorch 2.15 (CPU), pandas 3.0, matplotlib 3.11, networkx 3.7, Biopython 1.88.
