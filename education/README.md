# Protein Complex Jigsaw: Method → Tool → Education

The educational code is part of the installed package (`pcjigsaw.education`),
next to the research code it compiles from (`scijigsaw.cases`, `pcjigsaw.prob`,
`scijigsaw.tiles`). After installing from this repository (`python -m pip install -e .`):

```
pcjigsaw-teach check                  # recompute every answer-key number and compare with the paper
pcjigsaw-teach vamp2 vamp2_pack       # the VAMP2 activity, tile sets and advanced tasks
pcjigsaw-teach pack eif3 eif3_pack    # outreach + undergraduate pack for a small model
```

The VAMP2 board, the VAMP2 model, the teaching models and the stored GFlowNet results are part of the package. Tests check
that they are identical to `examples/vamp2` and `benchmark/gflownet/results`, so there is one model, not a teaching copy.
The scripts in this folder are thin wrappers around the package.

The teaching material is not a separate biological model. It draws the **same accepted model** that the research
calculation uses, with the same words:

| In the accepted model | In the tool | In the student activity |
|---|---|---|
| interface between two subunits | two subunits or subcomplexes may join | matching connectors: a join that is allowed |
| binding dependency (A before B) | B is added only when A is present | a bridge piece that is seated only after its supports |
| competition (A or B) | A and B are never in the same complex | alternative occupancy: pieces compete for one socket |
| intermediate asked about | its support among the allowed pathways | "can this state be built?" |
| a revised model | allowed pathways and supports are recomputed | pieces, cues and answer key are regenerated |

- **Method:** evidence with its source, explicit acceptance, a chosen assembly mode, and an exact calculation.
- **Tool:** makes the same relations executable, inspectable and revisable.
- **Education:** exposes those relations as construction, prediction, counterfactual and explanation tasks.

Students construct, test, explain and revise; they do not reproduce the professional computation.

**Every answer is computed from the model.** When the evidence changes, the
research analysis and the answer key are regenerated together; nothing is
edited by hand. `tests/test_teaching_pack.py` pins the answer keys to the
paper:
- VAMP2: 252 of 5,040 binding orders, 536 assembly trees, and 336 → 252 after the 1KIL revision;
- eIF3: 6 binding orders, 14 assembly trees, and Tif34–Tif35 in 5 of 14.

The research results and the teaching material therefore agree by construction. It does not establish learning gains, which would need a
separate prospective study.

## 1. The VAMP2 activity (main implementation)

```
pcjigsaw-teach vamp2 OUTDIR          # or: python -m pcjigsaw.education vamp2 OUTDIR
```

The activity has four steps, using the board in `examples/vamp2` and the research model in
`scijigsaw.cases.VAMP2`:

1. **Interfaces and the core.** Close SNAP25 + Syntaxin-1A + VAMP2. All three pairs are declared interfaces.
2. **Binding dependencies.** Seat the bridges:
   - Syt-1 needs SNAP25 + Syntaxin-1A;
   - Complexin needs Syntaxin-1A + VAMP2;
   - no Syt-1–Complexin interface is declared.
3. **Competition.** SNAP25, AP180 and CALM bind the same declared VAMP2 site, so they are alternatives and never simultaneous.
4. **Exact count and revision.**
   - 252 of 5,040 binding orders are allowed.
   - Re-extracting PDB 1KIL moved Complexin from VAMP2 + SNAP25 to Syntaxin-1A + VAMP2, changing 336 to 252.

Outputs:
- `vamp2_steps.pdf` — the four-step figure, drawn from the model;
- `vamp2_activity.pdf` and `vamp2_answers.pdf` — student sheet and answer key;
- `kit_student.pdf` and `kit_teacher.pdf` — the printable tile sets, with identical cut geometry;
- `advanced_worksheet.pdf` and `advanced_answers.pdf` — three advanced tasks:
  - **A. Assembly mode:** why eIF3 Tif34–Tif35 has support 0/6 in nucleated assembly but 5/14 in modular assembly;
  - **B. Weights:** using the reported GTEx result (252 binding orders allowed, N_eff 57.8 ± 18.4), why what is allowed is unchanged, why N_eff falls, and why rescaling all abundances changes nothing;
  - **C. Learned samplers:** when a GFlowNet can be trusted, judged against the exact calculation using `benchmark/gflownet/results`;
- `vamp2_answers.json` — every number used.

Task B introduces no new numbers: it quotes the GTEx result from the paper, and the generator verifies on the research model that positive weights keep all 252 binding orders and that global rescaling is exact.

## 2. Packs for any small model

```
pcjigsaw-teach pack eif3 OUTDIR       # built-in: eif3, chain4, cycle4; or a directory
```

From `proteins.csv` and `interactions.csv` (plus an optional `model.json` with
`seed` and `query`), this writes:
- tile kits;
- a school outreach card (grow from one piece, class count, change one rule, break a connection) with facilitator notes;
- an undergraduate worksheet with an answer key: binding orders against assembly trees, removal of an interface, uniform against exact weighting of the steps, and scores on a chain and on a ring.

Teaching models contain interfaces only. Keep them to about eight subunits.

Ready-made packs (regenerated by the commands above) are in `packs/`:
- `vamp2`
- `eif3`
- `chain4`
- `cycle4`

## Notes for teachers

- **Possible is not frequent.** Counts and supports describe what the declared model permits, not how often something happens in a cell.
- **Connectors are keys, not molecular surfaces.** The activity shows which binding orders are allowed; rates are a separate question.
- **Placeholder values in the eIF3 tiles.** The `kd_nM` and site columns in the eIF3 teaching CSV are placeholders the tile renderer needs; no count uses them.
