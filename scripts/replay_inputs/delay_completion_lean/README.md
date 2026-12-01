# Which missing delay combinations follow from the observed ones

Suppose the numerical delay is the sum of a contribution from each digit. Given high and low codes $h,l$ and alternate codes $x,y$, an observed three-corner rectangle predicts the fourth:
\[
D(h,l)=D(h,y)-D(x,y)+D(x,l).
\]
Lean proves the equality for every additive commutative group. Exact agreement on those three known values forces exact agreement on the held value. In the test pattern with four high codes and eight low codes, hold $l$ whenever its integer half equals $h$. Every held pair has a fully observed rectangle and the algebra identifies all eight missing values. An unrestricted table can change any one held value and preserve every observed value.

For real-valued observations, if each of the three corner estimates is within $\epsilon$, the reconstructed held value is within $3\epsilon$. The signs $+\epsilon,-\epsilon,+\epsilon$ attain that upper bound. The proof assumes the additive form and estimates of numerical values. A separate simulation tests inference from noisy answers with no direct address labels. [Answer-only experiment](../generated_delay_completion/README.md)

Seven Lean 4.23.0 declarations compile with Mathlib v4.23.0 and warnings as errors. [Source](DelayCompletion.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/delay_completion_lean/check.sh "$mathlib" "$lean" "$lake"
~~~
