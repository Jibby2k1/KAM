# Natural checkerboard evidence in Lean

Every row and column of the two-station, two-date grid has one wet and one dry binary outcome. A fixed deterministic station-only rule gives one prediction for each row. Exactly one of the two dates in that row matches the prediction, so it gets 2/4 across the equally counted grid. The date-only argument counts one correct station per column. These statements restrict the classifier's input to the named factor.

When the alternating relation is known, one observed payload with its station and date determines the four categories. Moving to a cell that differs in exactly one coordinate flips the category. Moving across both coordinates preserves it. Without any payload, if the supplied metadata and requested station-date coordinates are identical for the two possible grids, the opposite orientations both fit that observation. They disagree at every requested cell. This is an identifiability statement under fixed metadata. Metadata correlated with orientation and probabilities over the two completions are outside the theorem.

## Worked precipitation example

The following hypothetical values use the NOAA prospect's dry category of recorded zero and wet category of at least 1.0 mm.

| Station | First date | Second date |
| --- | ---: | ---: |
| A | 0.0 mm, dry | 1.4 mm, wet |
| B | 2.1 mm, wet | 0.0 mm, dry |

With the alternating relation available, B on the first date being wet determines that A on the second date is wet, even with A's relevant reading hidden. It determines the binary category. The amount 1.4 mm still requires its own reading. For an evidence-removal control that excludes this route even if the model infers the relation, hide all four grid payloads and equivalent copies, then restore the exact target payload or a matched-format non-grid sham. Side channels in the remaining context require a separate audit. [NOAA source prospect](../noaa_precipitation_binding/PROSPECTIVE.md)

## Verification

From this directory, run `lean -DwarningAsError=true NaturalCheckerboard.lean` with Lean 4.23.0. The file uses Lean's core library and prints the axiom dependencies for all seven public theorems. [Lean source](NaturalCheckerboard.lean) · [Compiler and axiom audit](lean-audit.txt)
