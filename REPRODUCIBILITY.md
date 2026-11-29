# Reproducing the results of the manuscript

*Protein Complex Jigsaw: exact counting and evidence-based weighting of protein complex assembly pathways* (Liò and Liò).
`RESULTS_INDEX.csv` lists, for each reported result, the script, the command and the output.

## Where things are

| Path | Contents |
|---|---|
| `src/`, `examples/`, `education/`, `tests/` | the exact engine, encodings, teaching material and tests |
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
    python verify_paper.py                                 # 79 numerical checks
    python -m pytest -q                                    # includes the trained join-proposing GFlowNet against the exact log Z of 7ARC
    cd research/pcj_gfn
    python exact_7arc.py ../results/7arc_contacts_annotated.csv        # 30,846 subcomplexes, 1.2e13 trees, log Z = 30.9458
    cd modules && python c1_contacts.py ../../../structures            # 7ARC: 46 interfaces; 7ARD: 51 chains, 189 interfaces

## Things to know

- Neural training is seeded, but the reported runs were stopped by time and several were resumed from checkpoints, so a
  new run will be close to, not identical with, the reported one. The trained models are included so that the reported
  evaluations can be repeated exactly. All runs were made on two CPU cores.
- The 7ARC models of the join-proposing GFlowNet were trained with an earlier version of the code that processed all
  pairs of parts; the present version processes only pairs sharing an interface and gives the same results on them.
- Results for the complete complex I (51 chains) are approximate: no exact answer exists, and the checks are the
  agreement of two runs on log Z and the effective sample size.
- Section numbers quoted inside older scripts refer to earlier drafts of the manuscript; `RESULTS_INDEX.csv` gives the current ones.
- Versions used for the last check: Python 3.13, NumPy 2.5, SciPy 1.18, PyTorch 2.15 (CPU), pandas 3.0, matplotlib 3.11, networkx 3.7, Biopython 1.88.
