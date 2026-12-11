# Protein Complex Jigsaw v5.11

Nothing in v5.10 changed. The sampler built on Weisfeiler–Lehman refinement, PCJ-WLGFN, was trained for longer and two larger
descriptions were tried; the training script gained two options, and the runs and their results are added. The paper's claims about
the exact calculation are untouched.

## What is new

- **The sampler improves with the training budget (`results_longer/`).** Three seeds of `--ablate wl` at 3,000 steps instead of the
  1,500 steps of the reported runs, for each of the three weightings. With atom pairs, the weighting of the article, the mean total
  variation from the exact split probabilities on 7ARC falls to 0.026–0.028 in 39 minutes a run, against 0.033–0.034 at 1,500 steps
  and 0.029–0.031 for the learned encoder of PCJ-GFN in about 100 minutes: the fixed description is at least as accurate as the
  learned one at under half its cost. Without weights 0.0234–0.0238 against 0.027, and with the weighting in which early joins count more and the learned score,
  0.034–0.041 against 0.042–0.048. The loss had not plateaued at 1,500 steps, so the reported figures were conservative rather than wrong.

- **Averaging log F over runs (`ensemble_eval.py`).** The policy scores a split by log w(A,B) + log F(A) + log F(B), so it depends on
  differences of log F while the runs differ most in the level; averaging log F over seeds is therefore the natural combination and
  needs no further training. It beats every individual run, and improves log Z markedly where the seeds agree. The script reads each
  run's description, exact base, weighting and beta from its own `.json`, so runs of one kind are not read as another.

- **Two larger descriptions, both worse (`results_ablate2/`, `--ablate wl2` and `--exact-base K`).** A richer refinement — four
  rounds, a third channel, sums beside means, a deeper head — is worse (0.068 and 0.056 against 0.027 and 0.042), which supports the
  published feature set rather than weakening it. Taking the base of the recursion exactly for subcomplexes of four subunits or
  fewer is also worse (0.036 and 0.048): the error at those sizes becomes zero and the error just above grows, because a fixed base
  leaves a seam in a function whose differences are what the policy uses.

## Usability

- The repository root held 45 loose files and now holds 28. The notes of every release are in `docs/release_notes/`, and two files
  kept only for the record are in `legacy/`. Nothing that the test suite, the examples or the article refer to was moved: the
  browser view (`sj_visual.py`), the modules it uses and the one-off scripts of the case studies are still in the root, and a new
  section of `README.md` says what each of them is.
- `README.md` opens with a quickstart: one command on a bundled example, then the two commands that take a structure file to a
  result, with `--json` for a pipeline.
- A `Dockerfile` builds the engine, the command line and the test suite, so the tool can be run with nothing installed but Docker.

## Two things worth knowing about the runs

- The weights of the join can be negative under the weighting with time and the learned score — 28 of the 46 interfaces of 7ARC are
  negative — so any transform added to this model has to be defined on the whole real line. A plain logarithm is not.
- A leftover `.ckpt` makes a run of the same name resume rather than start afresh. Remove it before repeating a run; one result of
  this release had to be recomputed for that reason.
