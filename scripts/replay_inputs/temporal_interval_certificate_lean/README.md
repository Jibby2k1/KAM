# Certify an exact retained version under bounded publication clocks

Give every retained raw version a distinct numeric priority, after rejecting ambiguous original version spellings at the same rank. At an inclusive cutoff \(t\), the reference answer is the greatest eligible numeric rank. The clock for row \(i\) takes an unknown value within a supplied integer interval \([l_i,h_i]\). This models the typed cutoff rule used in the CRAN experiment.

The two extreme clocks use every lower endpoint or every upper endpoint. The lower endpoints include every possibly eligible row. The upper endpoints include only definitely eligible rows. The following conditions are equivalent if every clock assignment in the interval box is allowed.

- A fixed version \(v\) wins at the cutoff in every allowed clock.
- The greatest possibly eligible version and the greatest definitely eligible version are both \(v\).
- The row \(v\) is present, \(h_v\le t\), and every present higher version \(w\) has \(t<l_w\).

Lean proves the corresponding absence rule. If even the earliest clock has no eligible row, all admissible clocks are empty at the cutoff. Different winners at the two extremes supply two incompatible admissible outcomes. A winner only at the earliest clock gives an eligibility ambiguity. Narrower valid bounds retain any earlier certificate.

The pointwise rule still suffices under arbitrary correlated clocks inside the intervals. It is necessary when each individual lower and upper endpoint can occur in a feasible clock assignment. The endpoints need not all occur together. The formal result also covers one shared but unknown civil-to-UTC offset from a closed range. A deliberately wider envelope can cause conservative abstention if its added endpoints cannot occur.

At two different cutoffs, greatest eligible rank is nondecreasing. Two distinct certified versions rule out a single shared answer on a changed pair. For a controlled stable pair, the additional witnessed higher version definitely published after the cutoffs shows that cutoff-blind maximum rank must miss the earlier answer. All statements concern the finite captured roster and supplied clocks. The proof cannot establish the publisher's timezone, removed versions, present or past repository installability, or lexical extraction of a raw version. [CRAN source decisions](../cran_broad_clock_join/README.md) · [Exact-clock shortlist theorem](../temporal_cutoff_shortlist_lean/README.md)

## Verification

Lean and Mathlib 4.23.0 compile all **15** named statements and the [axiom check](lean-audit.txt) with warnings treated as errors. The independent [integer fixture](exact-fixture.json) enumerates small interval boxes and shared offsets. It checks both notions of ambiguity, later higher controls, and a correlated example with attainable marginal extremes and absent joint extremes.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
