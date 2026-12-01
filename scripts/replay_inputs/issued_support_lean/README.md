# Verify the support edition as a separate temporal outcome

Fix two displayed editions with issue times $a\le b$, and assume the earlier edition is already issued by the query cutoff $t$. Choose the later edition exactly when $b \le t$. Lean verifies that the selected edition is eligible and has maximal issue time among the two eligible editions. When a cutoff before $b$ becomes a cutoff at or after $b$, the correct support edition switches.

A stable numeric value can stay correct on both sides of that cutoff while the earlier support becomes stale. If the two values differ, a single constant answer cannot be correct on both sides. A support metric and a numeric metric therefore assess different parts of the retrieval task. The separate forecast-valid time can be later than the query cutoff while an already issued forecast for that target remains eligible.

This proof concerns two displayed editions with ordered recorded issue times. It applies to a closed shown roster with a known earlier eligible record. The recorded issuer clock is an input to the theorem. [Frozen NOAA panel](../nhc_issued_cutoff_reader_panel/README.md)

Eight Lean 4.23.0 statements compile with Mathlib v4.23.0 and warnings as errors. Only propositional extensionality appears in the nonempty axiom entries. [Source](IssuedSupport.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/issued_support_lean/check.sh "$mathlib" "$lean" "$lake"
~~~
