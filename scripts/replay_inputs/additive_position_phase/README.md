# Why a common sinusoidal shift can change an additive-position score

For learned projections with a bilinear score \(B\), write the input vectors as content plus position. Rotate or otherwise replace the positional vectors \(p,q\) by \(p',q'\), holding content \(x,y\) fixed. Lean checks
\[
B(x+p',y+q')-B(x+p,y+q)=B(x,q'-q)+B(p'-p,y)+B(p',q')-B(p,q).
\]
If the pure-position term is preserved, the change equals the two content–position terms. Score invariance then holds exactly when those terms cancel.

For the sine and cosine position pair, a common shift preserves the ordinary pure-position dot product. The checked counterexample keeps query content \((1,0)\) and key content \((0,0)\). Shifting both original angles from zero to \(\pi/2\) changes the total score from 2 to 1, despite preserving the pure-position term. Lean also checks that coordinate SiLU fails to commute with sign inversion at every nonzero input.

These statements apply to exact real arithmetic and the named projection operations. They explain why a shared positional Gram matrix is insufficient for additive-input score invariance. Trained multi-layer localization needs the corresponding positional interventions. [Held-out phase test](../contextual_qk_delayed_copy_phase/README.md) · [Existing rotary identity](../../../docs/research/LearningDynamics.lean)

## Verification

Six Lean 4.23.0 statements compile with Mathlib v4.23.0 and warnings as errors. The proof reuses the existing SiLU sign facts. [Source](AdditivePhase.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/additive_position_phase/check.sh "$mathlib" "$lean" "$lake"
~~~
