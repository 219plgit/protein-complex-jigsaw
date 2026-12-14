# Release notes, version 6.0

The three outputs that answer "how far can this answer be trusted, and what rests on what" are now complete,
which is what the major number marks. Versions 5.14 and 6.0 added them one at a time; the exact calculation
itself, its results and the research code behind them are unchanged since 5.13, and everything reported in
the article still holds.

The three, with the version that introduced each:

- `--reliability` (5.14): for each subunit, how far an approximate answer can be trusted around it, from the
  interface network alone.
- `--evidence-shapley` (5.14): the support of a named subcomplex divided between the interfaces, by
  evaluating every subset of them.
- `--descriptor-column` (6.0): what each descriptor of an interface contributes to the support of the
  subcomplexes seen in experiments, in this complex.

None of them needs a trained model, and only the first needs no exact calculation at all, so the three can
be read in that order as a complex grows past what can be computed exactly.

## Added in 6.0

- `pcjigsaw-analyse --observed A+B+C --descriptor-column COL` says what each descriptor of an interface
  contributes to the support of the subcomplexes seen in experiments **in this complex**. The columns of the
  interface table are the players: the value of a set of them is the mean log support of the named
  subcomplexes when an interface's score is the product of those descriptors, the unweighted model is the
  empty set, and each descriptor is given its Shapley value, what it adds averaged over every set it can
  join. The values add up to what the whole set of descriptors adds, and the output states whether they do.

  Descriptors are standardised across the interfaces of the complex, as log1p then a z-score clipped at
  1.5, so that one cannot dominate by its units. A negative value means the observed subcomplexes are
  better supported without that descriptor.

  The supplement ranks descriptors across 25 complexes; this answers the other question, which descriptors
  account for what is observed in the complex in front of you. Every subset is evaluated, so
  `--descriptor-column` takes at most ten columns.

## Corrected in 6.0

- The release notes of 5.14 opened by calling it "one additional output" when it carried two. The file is
  corrected here; the published 5.14 tag is left as it is.

The automated test suite grows from 177 tests to 180.
