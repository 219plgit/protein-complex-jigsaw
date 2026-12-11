# PCJ 5.2: one vocabulary in the browser view

Version 5.2 changes the words shown by the browser view (`sj_visual.py`, `jigsaw_eif3.html`, `jigsaw_vamp2.html`) to those of the
article and of `pcjigsaw-analyse`. No calculation changes: the same engine and the same numbers as 5.0 and 5.1.
`verify_paper.py` passes 93 of 93 checks and the test suite passes.

## Changed
- The two views are named **nucleated** and **modular** (before: seed-anchored, merger trees), and the counts are labelled
  **binding orders** and **assembly trees** (before: mechanisms).
- **Subunits**, **interface**, **binding dependency** and **nucleus** replace components, contact, prerequisite and seed.
- The box that removes one interaction is headed **Remove an interaction**; it reports binding orders **lost** and **gained**, against
  the **accepted model**.
- An intermediate on every pathway is called **obligatory**.
- The messages that explain why a subcomplex cannot form use the same words.
- The page title is Protein Complex Jigsaw.
- When the modular view of a model shows the interfaces only, the page says so. This is the case for VAMP2: 5,412 assembly trees,
  the interface-only model of Supplementary Table S2; the basic model of the article, with its binding dependencies, has 1,242.
- `README.md` has a new section, "The browser view", with the command and what the page shows.

## Checked
- New test `tests/test_browser_view.py`: the page contains the words above and none of the earlier ones, reports 6 binding orders
  and 14 assembly trees for the eIF3 core, and the two stored pages carry the same words.
- Figure S5 of the Supplementary Information was taken from this version.
