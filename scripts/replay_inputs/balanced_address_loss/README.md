# What paired address-swap training asks the head to learn

Hold the context, roles and candidate layout fixed. Pick two valid keys whose requested answers are opposite. For raw A-minus-B margins write the first as \(c+\delta\) and the second as \(c-\delta\). The shared center is \(c\), and the address-dependent half-gap is \(\delta\). With A correct for the first key, the two gold-aligned margins are \(\delta+c\) and \(\delta-c\).

For the mean binary logistic loss, Lean verifies the following.

- For fixed \(\delta\), the unique minimum over \(c\) is zero. The cost at that minimum is \(\log(1+\exp(-\delta))\).
- For fixed \(c\), increasing \(\delta\) strictly reduces the loss.
- A reader that ignores the key has \(\delta=0\). It reaches the random-choice loss \(\log 2\) only at the zero-margin tie, and any other constant prediction has higher loss.
- Both addresses are strictly correct exactly when \(\delta>|c|\). A loss below \(\log 2\) ensures \(\delta>0\), which is weaker than getting both decisions right. The proof gives a tie counterexample. A loss below \((\log 2)/2\) forces both decisions to be right.

The proof imports the existing two-margin odds identity. The strict excess of the mean over the pooled logistic loss comes from a nonzero square of the two half odds whenever \(c\ne0\). Its conclusions apply to exact scores on a fixed pair. Shared model parameters, attainable score pairs and learned transfer still need empirical checks. [Earlier odds identity](../../../docs/research/EvidenceLoss.lean) · [Shared distractor margin](../supplied_event_voice_binding/README.md)

## Verification

Rebuild with the pinned Lean 4.23.0 and Mathlib v4.23.0. Both the dependency and extension compile with warnings as errors. [Lean source](BalancedAddressLoss.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/balanced_address_loss/check.sh "$mathlib" "$lean" "$lake"
~~~
