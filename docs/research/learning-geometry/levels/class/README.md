# Where a nonlinear query helps, and where two nonlinear readers coincide

**An affine reader loses one of the two required signs when it subtracts paired margins.** On the balanced synthetic task, it gets exactly half the keys right in expectation. Two absolute-value units recover all four sign combinations. A ReLU reader with a free linear term can represent exactly the same functions as this spline reader, with the same number of units.

These results describe the population law and which functions each reader can express. Optimization and generalization remain separate questions.

## One pair, two keys

The first query has signs $A,B\in\{-1,+1\}$ and the partner reverses $B$. The required first key is $U=AB$. The second key is the opposite. Let $S=UC$ be a shortcut. With nuisance vector $N$ and a constant coordinate, the pair is

$$
x=(A,B,S,N,1),\qquad x'=(A,-B,-S,-N,1).
$$

A single reader scores both rows. The paired difference $d=g(x)-g(x')$ gives first-key probability $\sigma(d)$ for key $+1$. The partner obtains the opposite assignment. This argument concerns a paired comparison with fixed keys.

### The affine cancellation

Write the two inputs as $h(A)+u(S)$ and $h(A)-u(S)$ at fixed $B,N$. For any affine margin $g(x)=Lx+c$,

$$
d=2L u(S).
$$

The shared term containing $A$ vanishes. A fixed linear change of coordinates preserves this cancellation, even if it mixes every coordinate. [Reader.lean](Reader.lean) proves it both for a general additive map with an intercept and for the specified linear reader. [Basis.lean](Basis.lean) handles the coordinate change.

### Why the balanced shortcut gives exactly half

Freeze the fitted reader, $B$, nuisance variables and orientation. Assume $A$ and $C$ are independent fair signs conditional on these fixed quantities. For each possible shortcut, both targets then occur with equal probability.

| $A$ | $C$ | Target $U$ | Shortcut $S$ |
|---:|---:|---:|---:|
| +1 | +1 | $B$ | $B$ |
| −1 | −1 | $-B$ | $B$ |
| +1 | −1 | $B$ | $-B$ |
| −1 | +1 | $-B$ | $-B$ |

Within each pair of rows with the same shortcut the margin difference is identical, while the correct key reverses. A strict choice gets one of two right. A tie gets half credit on each. [Balance.lean](Balance.lean) explicitly averages the four equally likely cases. The conclusion is exact under the population law. A finite sample can depart from 50%.

For the supervised key loss, averaging opposite targets at the same margin gives

$$
\frac12\log[(1+e^d)(1+e^{-d})]\ge\log 2.
$$

The bound follows from $e^d+e^{-d}\ge2$. A zero margin attains it.

### The noisy prediction has the same floor

For orientation $T\in\{-1,+1\}$ the true probability of a positive output is $r=1/2+0.3TU$. A pure correct key gives the nominal output probability 0.8. The model predicts

$$
p=1/2+0.3T(2\sigma(d)-1).
$$

Holding $S$ fixed pairs $r$ with $1-r$ at the same predicted $p$. Their mean binary log loss is $-\frac12\log[p(1-p)]\ge\log 2$, because $p(1-p)\le1/4$. The partner complements both probabilities and has the same loss. Expected top-one accuracy with half credit on ties is 50%. The zero reader achieves both loss floors. See [Outcome.lean](Outcome.lean) and [Basis.lean](Basis.lean).

## A construction inside the eight-unit reader

For $m$ hidden forms $z_i=W_i x$, the margin is

$$
g_f(x)=\frac1{\sqrt m}\sum_i [a_i z_i+\tanh(b_i)f(z_i)] .
$$

The linear reader uses $f(z)=z$, so its two coefficient paths combine into a single linear form. For the spline, $f(z)=|z|$. Let $m=8$, put $k=\sqrt8/(2\tanh 1)$, set every linear coefficient to zero, and use just two nonzero forms.

| Unit | Projection | Raw nonlinear parameter |
|---|---|---:|
| 1 | $k(A+B)$ | +1 |
| 2 | $k(A-B)$ | −1 |

The six inactive units have zero projections. The resulting function is

$$
g(x)=\tfrac12(|A+B|-|A-B|)=AB\quad\text{on the four sign corners}.
$$

Equal signs give magnitudes 2 and 0 before scaling. Opposite signs give 0 and 2. The partner therefore has margin $-AB$ and the paired difference $2AB$ always selects the correct key. The finite margin yields a correct-key probability of $\sigma(2)$, approximately 88.1%. Perfect key ranking does not mean the model assigns probability one to the correct key or reaches the noisy Bayes loss.

[Witness.lean](Witness.lean) verifies the actual eight-unit construction. [Basis.lean](Basis.lean) composes the forms with the inverse of a common invertible input map. That proves existence in the rotated basis, without assuming that a learner is given the inverse or discovers it.

## Why the one-knot spline and ReLU tie in expressive power

For one unit let $c=\tanh b$, so $|c|<1$. The elementary identity $|z|=2\max(z,0)-z$ suggests doubling $c$, which could violate its bound. Instead double the projection.

$$
a z+c|z|=\frac{a-c}{2}(2z)+c\max(2z,0).
$$

Going from the spline to ReLU, set $W'=2W$, $a'=(a-c)/2$, $b'=b$. Going back, set $W=W'/2$, $a=2a'+\tanh b'$, $b=b'$. Both directions preserve the raw nonlinear parameter. They act independently on each unit, including any intercept inside its projection.

[Reader.lean](Reader.lean) proves that these maps are inverses and that the two sets of realized score functions are equal. The conversion requires freely rescalable projections and a free linear term per unit. The same function can have different parameter norms, gradients and optimizer trajectories. A performance difference between these two readers would require an explanation beyond this function class comparison.

## Limits and replay

A correlated or reversed shortcut changes the probability table. An earlier representation already containing $AB$, context-dependent keys or a different pairing rule can invalidate the cancellation argument. The proof covers the specific synthetic fixed-key margins. General dot-product attention, natural-data transfer, compute comparisons, calibration of trained models and convergence lie outside its scope.

Use Lean 4.23.0 with built Mathlib v4.23.0 and dependencies on LEAN_PATH. Run **bash proof.sh** here, optionally setting LEAN_BIN to the Lean executable. The [script](proof.sh) treats warnings as errors and compares the 41 theorem names with the [axiom audit](audit.log). Only propext, Classical.choice and Quot.sound are permitted.
